import argparse
import os
import warnings
from math import sqrt
from pathlib import Path

import json
# tambahan: pelestarian file BPE pada checkpoint NER
import shutil
import torch
import random
from torch.utils.data import RandomSampler, DataLoader, SequentialSampler
from tqdm import tqdm
from torch import optim

# ini di-comment
# from openbioner.models.trainer import Trainer
# -----------------------------------------------------------------------------------------------------
# tambahan
from openbioner.models.trainer import Trainer, set_seed
# -----------------------------------------------------------------------------------------------------
from openbioner.utils.evaluation_before import evaluator_tagger
from openbioner.dataloaders.batch_processor import BatchProcessor
from openbioner.dataloaders.dataloader import EntityRecognitionMultiClassDataset, EntityRecognitionDataset
from openbioner.models.entity_descriptions import get_entity_descriptions_negative, get_entity_descriptions
from openbioner.models.transformers_ner import load_bert_model
# tambahan: tokenizer final ketika resume sudah menyelesaikan Refine
from openbioner.backbones.factory import load_backbone_tokenizer
# ini di-comment
# from openbioner.utils.readers import read_data_ontonotes, read_data_medmentions, read_data_iob
# ---------------------------------------------------------------------------------------------------
# tambahan
from openbioner.utils.readers import (
    read_data_ontonotes,
    read_data_medmentions,
    read_data_iob,
    read_data_humaid
)
# ---------------------------------------------------------------------------------------------------

import nltk
nltk.download('punkt')

# ini di-comment
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# warnings.simplefilter('ignore')
# -----------------------------------------------------------------------
# tambahan
device = None
warnings.simplefilter('ignore')
# -----------------------------------------------------------------------------------------------


# ini di-comment
# def train(epoch, train_set, processor):
#     dataset = iter(train_set)
#     pbar = tqdm(dataset)
#     moving_loss = 0
#     net.train()
#     n = 1
#     for data in pbar:
#         net.zero_grad()
#         batch = tuple(t.to(device) for t in data)
#         inputs = processor.batch_to_dict(batch)
#         __, loss = net(**inputs)
#         loss.backward()
#         optimizer.step()
#         moving_loss += sqrt(loss.cpu().item())

#         pbar.set_description(
#             'Epoch: {}; Loss: {:.5f}; Moving Loss: {:.5f};'.format(
#                 epoch + 1, loss.cpu().item(), moving_loss / n
#             )
#         )
#         n += 1
# ----------------------------------------------------------------------------------

# tambahan
def train(epoch, train_set, processor, expected_num_classes):
    pbar = tqdm(train_set)
    moving_loss = 0.0
    net.train()
    n = 1

    for data in pbar:
        optimizer.zero_grad(set_to_none=True)

        batch = tuple(t.to(device) for t in data)
        inputs = processor.batch_to_dict(batch)

        # Validasi jumlah input kandidat:
        # 1 baseline NEG + jumlah positive entity types
        expected_candidates = expected_num_classes

        if inputs["input_ids"].shape[0] != expected_candidates:
            raise ValueError(
                f"Jumlah input kandidat salah. "
                f"Expected: {expected_candidates}, "
                f"Actual: {inputs['input_ids'].shape[0]}"
            )

        predictions, loss = net(**inputs)

        # Validasi jumlah kelas output model
        if predictions.shape[-1] != expected_num_classes:
            raise ValueError(
                f"Dimensi output model salah. "
                f"Expected: {expected_num_classes} kelas, "
                f"Actual: {predictions.shape[-1]} kelas."
            )

        # Validasi target label
        labels = inputs["labels"]
        valid_labels = labels[labels != -100]

        if valid_labels.numel() == 0:
            raise ValueError("Tidak ditemukan target label yang valid.")

        if valid_labels.min().item() < 0:
            raise ValueError("Target label memiliki indeks negatif selain -100.")

        if valid_labels.max().item() >= expected_num_classes:
            raise ValueError(
                f"Target label di luar rentang kelas. "
                f"Maximum target: {valid_labels.max().item()}, "
                f"Jumlah kelas: {expected_num_classes}"
            )

        if not torch.isfinite(loss):
            raise ValueError(
                f"Loss tidak valid pada epoch {epoch + 1}: {loss.item()}"
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            net.parameters(),
            args.max_grad_norm
        )

        optimizer.step()

        current_loss = loss.detach().item()
        moving_loss += current_loss

        pbar.set_description(
            "Epoch: {}; Loss: {:.5f}; Moving Loss: {:.5f}".format(
                epoch + 1,
                current_loss,
                moving_loss / n
            )
        )

        n += 1
# ----------------------------------------------------------------------------------


# def valid(epoch, val_set, processor):
#     dataset = iter(val_set)
#     pbar = tqdm(dataset)
#     moving_loss = 0
#     net.eval()
#     n = 1
#     with torch.no_grad():
#         for data in pbar:
#             batch = tuple(t.to(device) for t in data)
#             inputs = processor.batch_to_dict(batch)
#             __, loss = net(**inputs)

#             moving_loss += sqrt(loss.cpu().item())

#             pbar.set_description(
#                 'Epoch: {}; Loss: {:.5f}; Moving Loss: {:.5f};'.format(
#                     epoch + 1, loss.cpu().item(), moving_loss / n
#                 )
#             )
#             n += 1
#     return moving_loss / n

def valid(epoch, net, dev_datasets):
    print("Validation")
    avg_loss = 0.0
    task = 0
    f1_scores = []
    for dataloader in dev_datasets:
        # ini di-comment
        # trainer = Trainer(args, dataloader)
        # ---------------------------------------------------------------
        # tambahan
        trainer = Trainer(args, dataloader, model=net)
        # ---------------------------------------------------------------
        labels, preds, preds_prob, _ = trainer.predict()
        entity_labels_dev = dataloader.entity_labels
        sep_indicies = [f.sep_index for f in dataloader.features]

        texts = [f.text_list[0] for f in dataloader.features] if args.model == 'transformer' else None
        evaluator = evaluator_tagger(args, labels, preds, entity_labels_dev, sep_indicies, texts,
                                        save_results=True)
        f1_scores.append((evaluator.scores_chunk['overall']['f1_micro'], evaluator.scores_chunk['overall']['f1_macro']))

    return f1_scores
    


# ini di-comment
# def save(model, path, tokenizer):
#     Path(path).mkdir(exist_ok=True)
#     model.save_pretrained(path, safe_serialization=False)
#     tokenizer.save_pretrained(path)
# ----------------------------------------------------------------
# tambahan
def save_ner_tokenizer(tokenizer, path, backbone):
    path = Path(path)
    if backbone != "bertweet":
        path.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(str(path))
        return

    source_value = getattr(tokenizer, "merges_file", None)
    if source_value is None:
        raise ValueError("Lokasi BPE sumber BERTweet tidak tersedia.")

    source_bpe = Path(source_value).resolve()
    target_bpe = (path / "bpe.codes").resolve()
    if not source_bpe.is_file():
        raise FileNotFoundError(source_bpe)
    if source_bpe == target_bpe:
        raise ValueError(
            "Folder checkpoint NER harus berbeda dari folder tokenizer sumber."
        )

    path.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(path))
    shutil.copyfile(source_bpe, target_bpe)


def save(model, optimizer, path, tokenizer, stage,
         completed_group=0, completed_epoch=0):
    path = Path(path)

    # Validasi/pelestarian BPE dilakukan sebelum menulis bobot.
    save_ner_tokenizer(tokenizer, path, args.backbone)

    model_state = model.state_dict()
    torch.save(model_state, path / "pytorch_model.bin")
    model.bert.config.save_pretrained(str(path))

    run_config = dict(vars(args))
    run_config["device"] = str(args.device)
    experiment_config = {
        "arguments": run_config,
        "entity_labels": list(entity_labels),
        "broadscan_groups": [list(group) for group in broadscan_groups],
        "descriptions": {
            "broadscan": broadscan_descriptions,
            "refine": refine_descriptions,
        },
        "processed_train_rows": len(data_train),
    }

    training_state = {
        "model_state_dict": model_state,
        "optimizer_state_dict": optimizer.state_dict(),
        "stage": stage,
        "completed_group": completed_group,
        "completed_epoch": completed_epoch,
        "learning_rate": args.lr,
        "backbone": args.backbone,
        "entity_labels": entity_labels,
        "experiment_config": experiment_config,
    }
    torch.save(training_state, path / "training_state.pt")

    with open(path / "experiment_config.json", "w", encoding="utf-8") as stream:
        json.dump(experiment_config, stream, indent=2, ensure_ascii=False)

# ----------------------------------------------------------------


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='xEncoder')

    # General program settings and dataset setting
    parser.add_argument('--seed', type=int, default=42, help="Dataset limit")
    parser.add_argument('--mode', type=str, help="Select mode", default="tagger_multiclass")
    parser.add_argument('--setting', type=str, help="Select fine-tune mode (zero-shot or supervised)", default="zero-shot")
    # ini di-comment, ganti default dataset
    # parser.add_argument('--dataset', type=str, help="Select statistic", default="ontonotes")
    # ---------------------------------------------------------------------------------------------------
    # tambahan
    parser.add_argument('--dataset', type=str, help="Select dataset", default="humaid")
    # -----------------------------------------------------------------------------------------------
    parser.add_argument('--limit', type=int, default=None, help="Dataset limit")
    # ini di-comment, ganti default input path dataset
    # parser.add_argument('--input_path', type=str, help="Data folder path",
    #                     default="./data/OntoNotes_5.0_NER_BIO/conll-ontonotes-paper-wo-nt-zero-shot")
    # parser.add_argument('--entity_description_path', type=str, help="Entity description path",
    #                     default="./data/entity_descriptions")
    # --------------------------------------------------------------------------------------------------
    # tambahan
    parser.add_argument('--input_path', type=str, help="Data folder path",
                        default="./data/HUMAID-NER")
    parser.add_argument('--entity_description_path', type=str, help="Entity description path",
                        default="./data/HUMAID-NER")
    # --------------------------------------------------------------------------------------------------
    parser.add_argument('--entity_descriptions_mode', default='annotation_guidelines')

    # Transformer settings entity classification
    parser.add_argument("--add_boundaries", action="store_true",
                        help="Mask the entity in the text to assist generalization")
    parser.add_argument("--add_negative_samples", action="store_true",
                        help="Mask the entity in the text to assist generalization")

    # Transformer settings entity recognition
    parser.add_argument("--add_iob", action="store_true", help="Mask the entity in the text to assist generalization")
    parser.add_argument("--num_classes", default=4, type=int, help="Number of classes for enttiy recognition")
    parser.add_argument("--only_keep_relevant_classes", action="store_true",
                        help="Mask the entity in the text to assist generalization")

    # General task settings
    # tambahan: batas teknis input; description cap bukan angka wajib paper.
    parser.add_argument("--max_description_length", default=80, type=int,
                        help="Maximum description subtokens; inspect description coverage.")
    parser.add_argument("--max_sequence_length", default=128, type=int,
                        help="Maximum total tokens, including text, description, and specials.")
    parser.add_argument("--mask_entity", action="store_true",
                        help="Mask the entity in the text to assist generalization")
    # ini di-comment
    # parser.add_argument("--mask_probability", default=0.7, type=float, help="Dropout of linear layer.")
    # parser.add_argument("--max_samples", default=-1, type=int,
    #                     help="Max samples to consider from the train set.")
    # --------------------------------------------------------------------------------------------------
    # tambahan
    parser.add_argument("--mask_probability", default=0.7, type=float,
                        help="Legacy masking probability.")

    parser.add_argument("--broadscan_mask_probability", default=0.3, type=float,
                        help="Entity masking probability during BroadScan.")

    parser.add_argument("--refine_mask_probability", default=0.5, type=float,
                        help="Entity masking probability during Refine.")

    parser.add_argument("--max_samples", default=-1, type=int,
                        help="Max samples to consider from the train set.")
    # --------------------------------------------------------------------------------------------------
    

    # Model settings
    parser.add_argument('--model', type=str, help="Select model", default="transformer")
    # ini di-comment
    # parser.add_argument('--model_id', type=str, help="Select model id from HuggingFace repo", default="bert-large-cased")
    # ---------------------------------------------------------------------------------------------------
    # tambahan
    parser.add_argument(
        '--backbone',
        type=str,
        choices=[
            'bertweet',
            'crisistransformer',
            'crisisbert'
        ],
        default='bertweet',
        help='Select one backbone for Cross-Encoder'
    )
    # ---------------------------------------------------------------------------------------------------
    parser.add_argument('--model_type', type=str, default="BertTaggerMultiClass", help="Select model")
    # ini di-comment
    # parser.add_argument('--mask_entity_partially', type=bool, default=True)
    # ---------------------------------------------------------------------------------------------------
    # tambahan
    parser.add_argument(
        '--mask_entity_partially',
        action=argparse.BooleanOptionalAction,
        default=True
    )
    # ---------------------------------------------------------------------------------------------------
    parser.add_argument('--embedding_path', type=str, help="Specify embedding path", default = "../data/cc.en.300.vec")
    parser.add_argument("--linear_dropout", default=0.5, type=float, help="Dropout of linear layer.")
    parser.add_argument("--linear_units_symbol", default=100, type=int, help="Dropout of linear layer.")
    parser.add_argument("--adam_epsilon", default=1e-8, type=float, help="Epsilon for Adam optimizer.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument("--no_cuda", action="store_true", help="Whether not to use CUDA when available")

    parser.add_argument('-l', '--lr', type=float, default=0.000004, help='Learning rate')
    parser.add_argument('-e', '--epochs', type=int, default=10,
                        help='Legacy; active schedule is one pass per BroadScan group and two Refine epochs.')
    parser.add_argument('-b', '--batch', type=int, default=3, help='Mini-batch size')
    parser.add_argument('--per_gpu_eval_batch_size', type=int, default=16, help='batch size for evaluation')
    # ini di-comment
    # parser.add_argument('-o', '--output_dir', type=str, default='./',
    #                     help='Output folder where the model, and output files will be pickled')
    # ------------------------------------------------------------------------------------------------------------------
    # tambahan
    parser.add_argument(
        '-o', '--output_dir',
        type=str,
        default='./outputs',
        help='Output folder for model checkpoints'
    )
    parser.add_argument(
        "--neg_weight",
        type=float,
        required=True,
        help="Class weight for NEG class during training."
    )
    # ------------------------------------------------------------------------------------------------------------------
    parser.add_argument('-c', '--checkpoint', type=str, default="100", help='Checkpoint model')

    # tambahan
    parser.add_argument(
        '--resume_from',
        type=str,
        default=None,
        help='Resume from a BroadScan checkpoint, e.g. broadscan_group_3'
    )
    # --------------------------------------------------------------------------------------------------
    parser.add_argument('--val_steps', type=int, default=1,
                        help='validation steps')

    # ini di-comment
    # args = parser.parse_args()
    # args.device = torch.device("cuda:0" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    # --------------------------------------------------------------------------------------------------
    # tambahan
    args = parser.parse_args()
    set_seed(args)

    args.device = torch.device(
        "cuda:0"
        if torch.cuda.is_available() and not args.no_cuda
        else "cpu"
    )
    # --------------------------------------------------------------------------------------------------

    # tambahan
    print("\n========== EXPERIMENT CONFIGURATION ==========")
    print("Dataset:", args.dataset)
    print("Backbone:", args.backbone)
    print("Setting:", args.setting)
    print("BroadScan masking:", args.broadscan_mask_probability)
    print("Refine masking:", args.refine_mask_probability)
    print("BroadScan groups:", 5)
    print("Refine epochs:", 2)
    print("Output:", args.output_dir)
    
    device = args.device
    # --------------------------------------------------------------------------------------
    
    print(args)
    # ini di-comment
    # if args.dataset == 'ontonotes':
    #     data_train = read_data_ontonotes(args.input_path, 'train')
    #     data_dev = read_data_ontonotes(args.input_path, 'conll-2012-test')
    # elif args.dataset == 'medmentions':
    #     data_train = read_data_medmentions(args.input_path, 'train')
    #     data_dev = read_data_medmentions(args.input_path, 'test')
    # else:
    #     data_train = read_data_iob(args.input_path, 'train')
    #     data_dev = read_data_iob(args.input_path, 'test')
    # -------------------------------------------------------------------------------------

    # tambahan
    if args.dataset.lower() in ['humaid', 'humaid-ner']:
        data_train = read_data_humaid(args.input_path, 'train')
    else:
        raise ValueError("Eksperimen ini difokuskan pada HUMAID-NER.")
    # -------------------------------------------------------------------------------------
    
    if args.max_samples > 0:
        random.seed(args.seed)
        data_train = random.sample(data_train, args.max_samples)

    # Load the dataloader given the task
    # ini di-comment
    # if 'multiclass' in args.mode and 'tagger' in args.mode:
    #     entity_labels, entity_descriptions = get_entity_descriptions_negative(args.entity_descriptions_mode,
    #                                                                           args.dataset, 'train',
    #                                                                           filter_classes='filtered_classes' in args.mode,
    #                                                                           entity_description_path=args.entity_description_path, setting=args.setting)
    #     entity_labels_dev, entity_descriptions_dev = get_entity_descriptions_negative(args.entity_descriptions_mode,
    #                                                                                   args.dataset, 'test',
    #                                                                                   filter_classes='filtered_classes' in args.mode,
    #                                                                                   entity_description_path=args.entity_description_path, setting=args.setting)
    #     print("DATA DEV SAMPLE", data_dev[0])
    #     print("DEV Labels", entity_labels_dev)
    #     print("DEV descs", entity_descriptions_dev)
    # -------------------------------------------------------------------------------------------------------------------------------------

    # tambahan -> deskripsi terpisah untuk BroadScan dan Refine
    if 'multiclass' in args.mode and 'tagger' in args.mode:
        description_args = {
            "mode": args.entity_descriptions_mode,
            "dataset": args.dataset,
            "split": "train",
            "filter_classes": "filtered_classes" in args.mode,
            "entity_description_path": args.entity_description_path,
            "setting": args.setting,
        }

        broadscan_labels, broadscan_texts = (
            get_entity_descriptions_negative(
                **description_args,
                stage="broadscan"
            )
        )

        refine_labels, refine_texts = (
            get_entity_descriptions_negative(
                **description_args,
                stage="refine"
            )
        )

        if (
            len(broadscan_labels) != len(broadscan_texts)
            or len(refine_labels) != len(refine_texts)
            or len(set(broadscan_labels)) != len(broadscan_labels)
            or len(set(refine_labels)) != len(refine_labels)
        ):
            raise ValueError(
                "Jumlah label/deskripsi tidak cocok "
                "atau terdapat label duplikat."
            )

        if set(broadscan_labels) != set(refine_labels):
            raise ValueError(
                "BroadScan dan Refine harus memiliki "
                "himpunan tipe entitas yang sama."
            )

        entity_labels = list(broadscan_labels)

        broadscan_descriptions = dict(
            zip(broadscan_labels, broadscan_texts)
        )

        refine_descriptions = dict(
            zip(refine_labels, refine_texts)
        )

        # Kompatibilitas dengan referensi variabel lama.
        entity_descriptions = broadscan_descriptions

        print("Train entity labels:", entity_labels)
        print("BroadScan descriptions:", broadscan_descriptions)
        print("Refine descriptions:", refine_descriptions)
    # -------------------------------------------------------------------------------------------------------------------------------------
        # entity_labels_test, entity_descriptions_test = get_entity_descriptions_negative(args.entity_descriptions_mode,
        #                                                                                 args.dataset, 'conll-2012-test',
        #                                                                                 filter_classes='filtered_classes' in args.mode,
        #                                                                                 entity_description_path=args.entity_description_path)

    # ini di-comment
    # else:
    #     entity_labels, entity_descriptions = get_entity_descriptions(args.entity_descriptions_mode, args.dataset,
    #                                                                  'train',
    #                                                                  filter_classes='filtered_classes' in args.mode,
    #                                                                  entity_description_path=args.entity_description_path)
    #     entity_labels_dev, entity_descriptions_dev = get_entity_descriptions(args.entity_descriptions_mode,
    #                                                                          args.dataset, 'dev',
    #                                                                          filter_classes='filtered_classes' in args.mode,
    #                                                                          entity_description_path=args.entity_description_path)
    #     entity_labels_test, entity_descriptions_test = get_entity_descriptions(args.entity_descriptions_mode,
    #                                                                            args.dataset, 'conll-2012-test',
    #                                                                            filter_classes='filtered_classes' in args.mode,
    #                                                                            entity_description_path=args.entity_description_path)
    # --------------------------------------------------------------------------------------------------------------------------------

    
        # data_train = data_train[:args.max_samples]

# ini di-comment
    # if args.mode in ['tagger', 'tagger_filtered_classes']:
    #     data_train = EntityRecognitionDataset(args, 'train', data_train, entity_labels, entity_descriptions)
    #     data_dev = EntityRecognitionDataset(args, 'dev', data_dev, entity_labels_dev, entity_descriptions_dev)
    # elif args.mode in ['tagger_multiclass', 'tagger_multiclass_filtered_classes']:
    #     print("DATA train SAMPLE", data_train[0])
    #     print("train Labels", entity_labels)
    #     print("train descs", entity_descriptions)
    #     data_train = EntityRecognitionMultiClassDataset(args, 'train', data_train, entity_labels, entity_descriptions, remove_negatives=False)
    #     print("DATA DEV SAMPLE", data_dev[0])
    #     print("DEV Labels", entity_labels_dev)
    #     print("DEV descs", entity_descriptions_dev)
    #     data_dev = EntityRecognitionMultiClassDataset(args, 'test', data_dev, entity_labels_dev, entity_descriptions_dev, remove_negatives=False)
    # else:
    #     raise NotImplemented
    ###
# ----------------------------------------------------------------------------------------------------------------------------------------

# tambahan
    # BROADSCAN -> REFINE TRAINING

    # =====================================================
    # ENTITY TYPES AND BROADSCAN GROUPS
    # =====================================================

    if entity_labels[0] != "NEG":
        raise ValueError(
            f"Label pertama harus NEG, ditemukan: {entity_labels[0]}"
        )

    entity_types = [
        label for label in entity_labels
        if label != "NEG"
    ]

    if len(entity_types) != 10:
        raise ValueError(
            f"HUMAID-NER harus memiliki 10 entity types. "
            f"Ditemukan {len(entity_types)}: {entity_types}"
        )

    sampled_types = list(entity_types)
    group_rng = random.Random(args.seed)
    group_rng.shuffle(sampled_types)
    broadscan_groups = [
        sampled_types[i:i + 2]
        for i in range(0, len(sampled_types), 2)
    ]

    if len(broadscan_groups) != 5:
        raise ValueError(
            f"Harus ada 5 BroadScan groups, "
            f"ditemukan {len(broadscan_groups)}."
        )

    print("\n========== BROADSCAN CONFIGURATION ==========")
    print("Entity types:", entity_types)
    print("BroadScan groups:")

    for i, group in enumerate(broadscan_groups):
        print(f"Group {i + 1}: {group}")
        
    print("\n========== BROADSCAN CONFIGURATION ==========")
    print("Entity types:", entity_types)
    print("BroadScan groups:", broadscan_groups)

    # LOAD MODEL AND RESUME STATE
    resume_stage = "broadscan"
    completed_group = 0
    completed_epoch = 0

    if args.resume_from:
        resume_checkpoint = os.path.join(
            args.output_dir,
            args.resume_from
        )
        weight_file = os.path.join(
            resume_checkpoint,
            "pytorch_model.bin"
        )
        state_file = os.path.join(
            resume_checkpoint,
            "training_state.pt"
        )

        if not os.path.isfile(weight_file):
            raise FileNotFoundError(
                f"Checkpoint model tidak ditemukan: {weight_file}"
            )
        # Inisialisasi model dari checkpoint yang dipilih.
        args.checkpoint = args.resume_from
        net = load_bert_model(args, len(entity_labels))
        net.to(args.device)
        # Buat optimizer.
        optimizer = optim.AdamW(
            net.parameters(),
            lr=args.lr,
            eps=args.adam_epsilon
        )

        if os.path.isfile(state_file):
            # CHECKPOINT BARU: pulihkan model, optimizer, dan posisi training.
            try:
                training_state = torch.load(
                    state_file,
                    map_location=args.device,
                    weights_only=False
                )
            except TypeError:
                # Kompatibilitas dengan versi PyTorch lama.
                training_state = torch.load(
                    state_file,
                    map_location=args.device
                )

            net.load_state_dict(training_state["model_state_dict"])
            optimizer.load_state_dict(
                training_state["optimizer_state_dict"]
            )
            resume_stage = training_state["stage"]
            completed_group = training_state["completed_group"]
            completed_epoch = training_state["completed_epoch"]

            print("\nCheckpoint training berhasil dipulihkan.")
            print(f"Stage            : {resume_stage}")
            print(f"Completed group  : {completed_group}")
            print(f"Completed epoch  : {completed_epoch}")
        else:
            checkpoint_name = os.path.basename(
                os.path.normpath(args.resume_from)
            )

            if checkpoint_name.startswith("broadscan_group_"):
                completed_group = int(
                    checkpoint_name.split("_")[-1]
                )

                if not 1 <= completed_group <= len(broadscan_groups):
                    raise ValueError(
                        f"Nomor BroadScan group tidak valid: {completed_group}"
                    )

                if completed_group == len(broadscan_groups):
                    resume_stage = "refine"
                    completed_epoch = 0
                else:
                    resume_stage = "broadscan"
                    completed_epoch = 0

            else:
                raise ValueError(
                    "Checkpoint lama tanpa training_state.pt hanya "
                    "bisa dikenali otomatis jika namanya "
                    "broadscan_group_N."
                )

            print("\nCheckpoint lama berhasil dimuat.")
            print("Bobot model dipulihkan.")
            print("State optimizer tidak tersedia; Adam dimulai ulang.")
            print(f"Stage berikutnya   : {resume_stage}")
            print(f"Group selesai      : {completed_group}")

    else:
        # Training baru: inisialisasi dari backbone yang dipilih.
        net = load_bert_model(
            args, len(entity_labels), load_checkpoint=False
        )
        net.to(args.device)
        optimizer = optim.AdamW(
            net.parameters(),
            lr=args.lr,
            eps=args.adam_epsilon
        )

    # BROADSCAN
    for group_idx, active_labels in enumerate(broadscan_groups):
        # Lewati group yang sudah selesai
        if resume_stage in {"refine", "completed"} or group_idx < completed_group:
            print(f"Skipping BroadScan Group {group_idx + 1}")
            continue
        print(
            f"\n--- BroadScan Group {group_idx + 1}/{len(broadscan_groups)} ---"
        )
        print("Active entity types:", active_labels)

        args.mask_probability = args.broadscan_mask_probability
        args.mask_seed = args.seed + 1 + group_idx

        stage_dataset = EntityRecognitionMultiClassDataset(
            args=args,
            split='train',
            sentences=data_train,
            entity_labels=entity_labels,
            entity_descriptions=broadscan_descriptions,
            remove_negatives=True,
            active_entity_labels=active_labels
        )

        if len(stage_dataset) == 0:
            raise ValueError(
                f"BroadScan Group {group_idx + 1} menghasilkan dataset kosong."
            )

        print("BroadScan dataset size:", len(stage_dataset))
        print("Active entity labels:", active_labels)
        print("Mask probability:", args.mask_probability)

        stage_sampler = RandomSampler(stage_dataset)
        stage_processor = BatchProcessor(
            args=args,
            model=net,
            dataset=stage_dataset
        )
        stage_dataloader = DataLoader(
            stage_dataset,
            sampler=stage_sampler,
            batch_size=args.batch,
            collate_fn=stage_processor.collator
        )

        train(
            group_idx,
            stage_dataloader,
            stage_processor,
            expected_num_classes=1 + len(active_labels)
        )
        checkpoint_path = os.path.join(
            args.output_dir,
            f"broadscan_group_{group_idx + 1}"
        )

        save(
            model=net,
            optimizer=optimizer,
            path=checkpoint_path,
            tokenizer=stage_dataset.tokenizer,
            stage="broadscan",
            completed_group=group_idx + 1,
            completed_epoch=0
        )
        print("BroadScan checkpoint saved:", checkpoint_path)


    # REFINE
    print("\n========== REFINE ==========")
    args.mask_probability = args.refine_mask_probability
    refine_epochs = 2
    start_refine_epoch = (
        completed_epoch if resume_stage in {"refine", "completed"} else 0
    )
    if not 0 <= start_refine_epoch <= refine_epochs:
        raise ValueError("Posisi epoch Refine pada checkpoint tidak valid.")

    refine_dataset = None
    for epoch in range(start_refine_epoch, refine_epochs):
        # Pilihan implementasi: resample mention masking setiap epoch.
        args.mask_seed = args.seed + 10_000 + epoch
        refine_dataset = EntityRecognitionMultiClassDataset(
            args=args,
            split='train',
            sentences=data_train,
            entity_labels=entity_labels,
            entity_descriptions=refine_descriptions,
            remove_negatives=True,
            active_entity_labels=entity_types
        )
        if len(refine_dataset) == 0:
            raise ValueError("Refine dataset kosong.")

        print("Refine dataset size:", len(refine_dataset))
        print("Active entity labels:", entity_types)
        print("Mask probability:", args.mask_probability)
        print("Mask seed:", args.mask_seed)

        refine_processor = BatchProcessor(
            args=args, model=net, dataset=refine_dataset
        )
        refine_dataloader = DataLoader(
            refine_dataset,
            sampler=RandomSampler(refine_dataset),
            batch_size=args.batch,
            collate_fn=refine_processor.collator
        )

        print(f"\n--- Refine Epoch {epoch + 1}/{refine_epochs} ---")
        train(
            len(broadscan_groups) + epoch,
            refine_dataloader,
            refine_processor,
            expected_num_classes=1 + len(entity_types)
        )

        checkpoint_path = os.path.join(
            args.output_dir, f"refine_epoch_{epoch + 1}"
        )
        save(
            model=net,
            optimizer=optimizer,
            path=checkpoint_path,
            tokenizer=refine_dataset.tokenizer,
            stage="refine",
            completed_group=len(broadscan_groups),
            completed_epoch=epoch + 1
        )
        print("Refine checkpoint saved:", checkpoint_path)

    # Resume dapat selesai tanpa membangun dataset Refine baru.
    if refine_dataset is None:
        final_tokenizer = load_backbone_tokenizer(args.backbone)
    else:
        final_tokenizer = refine_dataset.tokenizer

    # =====================================================
    # SAVE FINAL CHECKPOINT
    # =====================================================
    final_path = os.path.join(
        args.output_dir,
        "final"
    )

    save(
        model=net,
        optimizer=optimizer,
        path=final_path,
        tokenizer=final_tokenizer,
        stage="completed",
        completed_group=len(broadscan_groups),
        completed_epoch=refine_epochs
    )

    print("\n========== TRAINING COMPLETED ==========")
    print("Final model saved:", final_path)
# -------------------------------------------------------------------------------------------------------------------------
    
    # ini di-comment, mengikuti entity labels
    # print("Train data size", len(data_train))

    # net = load_bert_model(args, 1)
    # train_sampler = RandomSampler(data_train)
    # train_processor = BatchProcessor(args=args, model=net, dataset=data_train)
    # train_dataloader = DataLoader(data_train, sampler=train_sampler,
    #                               batch_size=args.batch,
    #                               collate_fn=train_processor.collator)
    # dev_sampler = SequentialSampler(data_dev)
    # dev_processor = BatchProcessor(args=args, model=net, dataset=data_dev)
    # dev_dataloader = DataLoader(data_dev, sampler=dev_sampler,
    #                             batch_size=args.batch,
    #                             collate_fn=dev_processor.collator)
    # optimizer = optim.Adam(net.parameters(), lr=args.lr)
    # ------------------------------------------------------------------------------

    # training
    # ini di-comment
    # steps = 0
    # best_score_so_far = None #0.7766235825866308
    # early_termination = 0
    # dev_datasets = [data_dev]
    # for epoch in range(args.epochs):
    #     train(epoch, train_dataloader, train_processor)
    #     print("Saving model to", args.output_dir + "/" + args.checkpoint + "/")
    #     save(net, args.output_dir + "/" + args.checkpoint + "/", data_dev.tokenizer)
    #     if steps % args.val_steps == 0:
    #         f1_micro_score, f1_macro_score = valid(epoch, net, dev_datasets)[0]
    #         print("F1 micro (span level)", f1_micro_score)
    #         print("F1 macro (span level)", f1_macro_score)
    #         if best_score_so_far is None or f1_micro_score > best_score_so_far:
    #             best_score_so_far = f1_micro_score
    #             print("Saving model to", args.output_dir + "/" + args.checkpoint + "_best/", "New score", best_score_so_far)
    #             save(net, args.output_dir + "/" + args.checkpoint + "_best/", data_dev.tokenizer)
    #             early_termination = 0

    #             # save results
    #             model_name_to_save = "openbioner" if "openbioner" in args.checkpoint else "baseline"
    #             os.makedirs(f'supervised_results/{args.dataset}/{model_name_to_save}/{args.max_samples}', exist_ok=True)
    #             with open(f'supervised_results/{args.dataset}/{model_name_to_save}/{args.max_samples}/eval.jsonl', 'a') as f:
    #                 json.dump({"epoch": epoch, "best_score": best_score_so_far}, f, ensure_ascii=False)
    #                 f.write('\n')
    #         else:
    #             early_termination += 1
    #             if early_termination == 3:
    #                 print("Early terminated")
    #                 break
    # -----------------------------------------------------------------------------------------------------------------------------

                
            #self.scores, self.scores_chunk, self.scores_recognition, self.scores_recognition_chunk
            # if best_score_so_far is None or best_score_so_far > score:
            #     best_score_so_far = score
            #     print("Saving model to", args.output_dir + "/" + args.checkpoint + "/", "New score", best_score_so_far)
            #     save(net, args.output_dir + "/" + args.checkpoint + "/", data_dev.tokenizer)
            #     early_termination = 0
            # else:
            #     early_termination += 1
            #     if early_termination == 2:
            #         print("Early terminated")
            #         break
