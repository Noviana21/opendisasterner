import argparse
import os
import warnings
from math import sqrt
from pathlib import Path

import json
import torch
import random
from torch.utils.data import RandomSampler, DataLoader, SequentialSampler
from tqdm import tqdm
from torch import optim

from openbioner.models.trainer import Trainer
from openbioner.utils.evaluation import evaluator_tagger
from openbioner.dataloaders.batch_processor import BatchProcessor
from openbioner.dataloaders.dataloader import EntityRecognitionMultiClassDataset, EntityRecognitionDataset
from openbioner.models.entity_descriptions import get_entity_descriptions_negative, get_entity_descriptions
from openbioner.models.transformers_ner import load_bert_model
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


def train(epoch, train_set, processor):
    dataset = iter(train_set)
    pbar = tqdm(dataset)
    moving_loss = 0
    net.train()
    n = 1
    for data in pbar:
        net.zero_grad()
        batch = tuple(t.to(device) for t in data)
        inputs = processor.batch_to_dict(batch)
        __, loss = net(**inputs)
        loss.backward()
        optimizer.step()
        moving_loss += sqrt(loss.cpu().item())

        pbar.set_description(
            'Epoch: {}; Loss: {:.5f}; Moving Loss: {:.5f};'.format(
                epoch + 1, loss.cpu().item(), moving_loss / n
            )
        )
        n += 1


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
def save(model, path, tokenizer):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    # Save OpenBioNER model weights
    torch.save(
        model.state_dict(),
        path / "pytorch_model.bin"
    )

    # Save backbone configuration
    model.bert.config.save_pretrained(str(path))

    # Save tokenizer
    tokenizer.save_pretrained(str(path))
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
    parser.add_argument("--max_description_length", default=150, type=int,
                        help="The maximum total input sequence length after WordPiece tokenization. Sequences")
    parser.add_argument("--max_sequence_length", default=300, type=int,
                        help="The maximum total input sequence length after WordPiece tokenization. Sequences")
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
        '--model_id',
        type=str,
        help="Select model id from HuggingFace repo",
        default="vinai/bertweet-base"
    )
    # ---------------------------------------------------------------------------------------------------
    parser.add_argument('--model_type', type=str, default="BertTaggerMultiClass", help="Select model")
    parser.add_argument('--mask_entity_partially', type=bool, default=True)
    parser.add_argument('--embedding_path', type=str, help="Specify embedding path", default = "../data/cc.en.300.vec")
    parser.add_argument("--linear_dropout", default=0.5, type=float, help="Dropout of linear layer.")
    parser.add_argument("--linear_units_symbol", default=100, type=int, help="Dropout of linear layer.")
    parser.add_argument("--adam_epsilon", default=1e-8, type=float, help="Epsilon for Adam optimizer.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument("--no_cuda", action="store_true", help="Whether not to use CUDA when available")

    parser.add_argument('-l', '--lr', type=float, default=0.000004, help='Learning rate')
    parser.add_argument('-e', '--epochs', type=int, default=10, help='The number of epochs')
    parser.add_argument('-b', '--batch', type=int, default=3, help='Mini-batch size')
    parser.add_argument('--per_gpu_eval_batch_size', type=int, default=16, help='batch size for evaluation')
    parser.add_argument('-o', '--output_dir', type=str, default='./',
                        help='Output folder where the model, and output files will be pickled')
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

    args = parser.parse_args()
    args.device = torch.device("cuda:0" if torch.cuda.is_available() and not args.no_cuda else "cpu")

    # tambahan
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
    # tambahan
    if 'multiclass' in args.mode and 'tagger' in args.mode:
        entity_labels, entity_descriptions = get_entity_descriptions_negative(
            args.entity_descriptions_mode,
            args.dataset,
            'train',
            filter_classes='filtered_classes' in args.mode,
            entity_description_path=args.entity_description_path,
            setting=args.setting
        )

        print("Train entity labels:", entity_labels)
        print("Train entity descriptions:", entity_descriptions)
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
    if args.mode not in ['tagger_multiclass', 'tagger_multiclass_filtered_classes']:
        raise ValueError("Eksperimen menggunakan tagger_multiclass.")

    entity_types = [
        label for label in entity_labels
        if label != "NEG"
    ]

    broadscan_groups = [
        entity_types[i:i + 2]
        for i in range(0, len(entity_types), 2)
    ]
    
        
    print("\n========== BROADSCAN CONFIGURATION ==========")
    print("Entity types:", entity_types)
    print("BroadScan groups:", broadscan_groups)

    # LOAD MODEL
    if args.resume_from:
        resume_checkpoint = os.path.join(
            args.output_dir,
            args.resume_from
        )

        checkpoint_file = os.path.join(
            resume_checkpoint,
            "pytorch_model.bin"
        )

        if not os.path.isfile(checkpoint_file):
            raise FileNotFoundError(
                f"Checkpoint tidak ditemukan: {checkpoint_file}"
            )

        args.checkpoint = args.resume_from

        print(f"\n========== RESUMING FROM {args.resume_from} ==========")
        print("Loading checkpoint:", checkpoint_file)

        if not args.resume_from.startswith("broadscan_group_"):
            raise ValueError(
                "Format checkpoint harus broadscan_group_N"
            )

        try:
            completed_group = int(args.resume_from.split("_")[-1])
        except ValueError:
            raise ValueError("Nomor BroadScan checkpoint tidak valid.")

        if not 1 <= completed_group <= len(broadscan_groups):
            raise ValueError("Nomor BroadScan checkpoint di luar rentang.")

        net = load_bert_model(args, len(entity_labels))

    else:
        print("\n========== STARTING BROADSCAN FROM BASE MODEL ==========")

        args.checkpoint = "base_model"
        net = load_bert_model(args, len(entity_labels))

        completed_group = 0

    optimizer = optim.Adam(net.parameters(), lr=args.lr)


    # BROADSCAN
    for group_idx, active_labels in enumerate(broadscan_groups):
        # Lewati group yang sudah selesai
        if group_idx < completed_group:
            print(f"Skipping BroadScan Group {group_idx + 1}")
            continue
        print(
            f"\n--- BroadScan Group {group_idx + 1}/{len(broadscan_groups)} ---"
        )
        print("Active entity types:", active_labels)

        args.mask_probability = args.broadscan_mask_probability

        stage_dataset = EntityRecognitionMultiClassDataset(
            args=args,
            split='train',
            sentences=data_train,
            entity_labels=entity_labels,
            entity_descriptions=entity_descriptions,
            remove_negatives=False,
            active_entity_labels=active_labels
        )
        print("BroadScan dataset size:", len(stage_dataset))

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

        train(group_idx, stage_dataloader, stage_processor)
        checkpoint_path = os.path.join(
            args.output_dir,
            f"broadscan_group_{group_idx + 1}"
        )

        save(net, checkpoint_path, stage_dataset.tokenizer)
        print("BroadScan checkpoint saved:", checkpoint_path)


    # REFINE
    print("\n========== REFINE ==========")

    args.mask_probability = args.refine_mask_probability

    refine_dataset = EntityRecognitionMultiClassDataset(
        args=args,
        split='train',
        sentences=data_train,
        entity_labels=entity_labels,
        entity_descriptions=entity_descriptions,
        remove_negatives=False,
        active_entity_labels=entity_types
    )

    print("Refine dataset size:", len(refine_dataset))

    refine_sampler = RandomSampler(refine_dataset)

    refine_processor = BatchProcessor(
        args=args,
        model=net,
        dataset=refine_dataset
    )

    refine_dataloader = DataLoader(
        refine_dataset,
        sampler=refine_sampler,
        batch_size=args.batch,
        collate_fn=refine_processor.collator
    )

    refine_epochs = 2

    for epoch in range(refine_epochs):
        print(f"\n--- Refine Epoch {epoch + 1}/{refine_epochs} ---")

        train(
            len(broadscan_groups) + epoch,
            refine_dataloader,
            refine_processor
        )

        checkpoint_path = os.path.join(
            args.output_dir,
            "final"
        )

        save(net, checkpoint_path, refine_dataset.tokenizer)

        print("Refine checkpoint saved:", checkpoint_path)

    print("\n========== TRAINING COMPLETED ==========")
    print("Final model:", os.path.join(args.output_dir, "final"))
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
