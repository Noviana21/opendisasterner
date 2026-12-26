""" Transformers for zero-shot NERC and NEC"""
from bdb import set_trace
import os
import random

import torch
from torch.nn import CrossEntropyLoss
# ini di-comment
# from transformers import BertModel, BertPreTrainedModel
# -----------------------------------------------------------------------------
# tambahan
from transformers import (
    BertModel,
    BertPreTrainedModel,
    AutoConfig,
    AutoModel
)
from openbioner.backbones.factory import load_backbone
# --------------------------------------------------------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# tambahan
def build_cross_encoder_config(args, num_classes, encoder):
    backbone_config = encoder.config

    hidden_size = getattr(
        backbone_config,
        "hidden_size",
        None
    )

    if hidden_size is None:
        hidden_size = getattr(
            backbone_config,
            "dim",
            None
        )

    if hidden_size is None:
        raise ValueError(
            f"Hidden size tidak ditemukan untuk backbone "
            f"{args.backbone}."
        )

    if args.neg_weight is None or args.neg_weight <= 0:
        raise ValueError(
            f"neg_weight harus berupa angka positif, "
            f"ditemukan: {args.neg_weight}"
        )

    backbone_config.finetuning_task = {
        "dropout_prob": args.linear_dropout,
        "transformer_finetune": True,
        "num_labels": num_classes,
        "no_cuda": args.no_cuda,
        "description_mode": args.entity_descriptions_mode,
        "dataset": args.dataset,
        "filter_classes": "filtered_classes" in args.mode,
        "hidden_size": hidden_size,
        "neg_weight": args.neg_weight
    }

    return backbone_config
# -----------------------------------------------------------------------------------------------------

# INI DI-COMMENT
# def load_bert_model(args, num_classes=None):
# -----------------------------------------------------------------------------------------------------
def load_bert_model(args, num_classes=None, load_checkpoint=True):
    if os.path.isfile(os.path.join(args.output_dir, args.checkpoint, "pytorch_model.bin")):
        print("Load model from:", os.path.join(args.output_dir, args.checkpoint, "pytorch_model.bin"))
    if args.model_type == "BertTagger":
        return BertTagger.from_pretrained(os.path.join(args.output_dir, args.checkpoint)) if os.path.isfile(
            os.path.join(args.output_dir, args.checkpoint, "pytorch_model.bin")) else BertTagger.from_pretrained(
            '../../../transformers/examples/mnli_output_large/', architectures=["BertTagger"],
            finetuning_task={"dropout_prob": args.linear_dropout, "transformer_finetune": True, "num_labels": 2,
                             "dataset": args.dataset})
    elif args.model_type == "BertTaggerMRC":
        return BertTagger.from_pretrained(os.path.join(args.output_dir, args.checkpoint)) if os.path.isfile(
            os.path.join(args.output_dir, args.checkpoint, "pytorch_model.bin")) else BertTagger.from_pretrained(
            'bert-large-cased', architectures=["BertTaggerMRC"],
            finetuning_task={"dropout_prob": args.linear_dropout, "transformer_finetune": True, "num_labels": 2,
                             "dataset": args.dataset})
    # ini-dicomment
    # elif args.model_type == "BertTaggerMultiClass":
    #     return BertTaggerMultiClass.from_pretrained(os.path.join(args.output_dir, args.checkpoint),
    #                                                 output_hidden_states=True).to(device) if os.path.isfile(
    #         os.path.join(args.output_dir, args.checkpoint,
    #                      "pytorch_model.bin")) else BertTaggerMultiClass.from_pretrained(args.model_id, #'dmis-lab/biobert-base-cased-v1.1',
    #                                                                                      architectures=[
    #                                                                                          "BertTaggerMultiClass"],
    #                                                                                      output_hidden_states=True,
    #                                                                                      finetuning_task={
    #                                                                                          "dropout_prob": args.linear_dropout,
    #                                                                                          "transformer_finetune": True,
    #                                                                                          "num_labels": num_classes,
    #                                                                                          "no_cuda": args.no_cuda,
    #                                                                                          "description_mode": args.entity_descriptions_mode,
    #                                                                                          "dataset": args.dataset,
    #                                                                                          "filter_classes": 'filtered_classes' in args.mode,
    #                                                                                          "dataset": args.dataset}).to(device)
    # ----------------------------------------------------------------------------------------------------------------------------------------------------
    
    # tambahan
    elif args.model_type == "BertTaggerMultiClass":
        # Load selected backbone through factory
        encoder = load_backbone(args.backbone)
        # Build Cross-Encoder configuration
        config = build_cross_encoder_config(
            args,
            num_classes,
            encoder
        )
        # Initialize Cross-Encoder with one selected backbone
        model = BertTaggerMultiClass(
            encoder=encoder,
            config=config
        )
        # Load existing OpenDisasterNER checkpoint if available
        checkpoint_path = os.path.join(
            args.output_dir,
            args.checkpoint,
            "pytorch_model.bin"
        )

        if load_checkpoint and os.path.isfile(checkpoint_path):
            print("Loading trained weights:", checkpoint_path)
            state_dict = torch.load(
                checkpoint_path,
                map_location=getattr(
                    args,
                    "device",
                    torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
                ),
                weights_only=True
            )
            model.load_state_dict(state_dict)

        device = getattr(
            args,
            "device",
            torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
        )

        model = model.to(device)

        print("\n========== CROSS-ENCODER CONFIG ==========")
        print("Backbone:", args.backbone)
        print("Model type:", type(encoder).__name__)
        print("Hidden size:", model.bert_output_size)
        print("Number of labels:", model.num_labels)
        print("Projection heads:")
        print("linear:", model.linear)
        print("linear_zero2:", model.linear_zero2)
        print("linear_zero3:", model.linear_zero3)
        print("Device:", device)

        return model
    # ------------------------------------------------------------------------------------------------------------------------------------------------
    elif args.model_type == "BertTaggerMultiClassIndependent":
        return BertTaggerMultiClassIndependent.from_pretrained(
            os.path.join(args.output_dir, args.checkpoint)) if os.path.isfile(
            os.path.join(args.output_dir, args.checkpoint,
                         "pytorch_model.bin")) else BertTaggerMultiClassIndependent.from_pretrained('bert-large-cased',
                                                                                                    architectures=[
                                                                                                        "BertTaggerMultiClassAtlernative"],
                                                                                                    finetuning_task={
                                                                                                        "dropout_prob": args.linear_dropout,
                                                                                                        "transformer_finetune": True,
                                                                                                        "num_labels": num_classes,
                                                                                                        "no_cuda": args.no_cuda,
                                                                                                        "description_mode": args.entity_descriptions_mode,
                                                                                                        "dataset": args.dataset,
                                                                                                        "filter_classes": 'filtered_classes' in args.mode})
    elif args.model_type == "BertTaggerMultiClassDescription":
        return BertTaggerMultiClassDescription.from_pretrained(
            os.path.join(args.output_dir, args.checkpoint)) if os.path.isfile(
            os.path.join(args.output_dir, args.checkpoint,
                         "pytorch_model.bin")) else BertTaggerMultiClassDescription.from_pretrained('bert-large-cased',
                                                                                                    architectures=[
                                                                                                        "BertTaggerMultiClassDescription"],
                                                                                                    finetuning_task={
                                                                                                        "dropout_prob": args.linear_dropout,
                                                                                                        "transformer_finetune": True,
                                                                                                        "num_labels": num_classes,
                                                                                                        "no_cuda": args.no_cuda,
                                                                                                        "description_mode": args.entity_descriptions_mode,
                                                                                                        "dataset": args.dataset,
                                                                                                        "filter_classes": 'filtered_classes' in args.mode})

    raise Exception("MODEL TYPE NOT FOUND, ABORT...")


class BertTaggerMultiClassIndependent(BertPreTrainedModel):
    def __init__(self, config):

        super().__init__(config)

        self.bert = BertModel(
            config)  # from_pretrained(config.finetuning_task['model_name'], output_hidden_states = config.output_hidden_states, output_attentions = config.output_attentions)
        self.num_labels = config.finetuning_task['num_labels']
        # tambahan
        self.neg_weight = float(
            config.finetuning_task["neg_weight"]
        )
        # -------------------------------------------------------------------------------------
        self.drop = torch.nn.Dropout(config.finetuning_task['dropout_prob'])
        self.bert_output_size = config.hidden_size
        self.linear = torch.nn.Linear(self.bert_output_size, 1)  # Number of classes 2
        self.linear_zero = torch.nn.Linear(self.bert_output_size, 1)  # Number of classes 2
        self.softmax = torch.nn.LogSoftmax(dim=2)
        self.finetune = config.finetuning_task['transformer_finetune']
        self.use_symbols = False
        self.dataset = config.finetuning_task['dataset']
        self.class_weight = [0.1 if self.dataset == 'medmentions' else 0.01] + [1] * (self.num_labels - 1)
        self.class_weight = torch.FloatTensor(self.class_weight).to(device)

        # self.device = 'cpu' if config.finetuning_task['no_cuda'] else 'cuda:0'
        self.description_mode = config.finetuning_task['description_mode']
        self.filter_classes = config.finetuning_task['filter_classes']

        self.init_weights()

    def forward(self, *args, input_ids, attention_mask, token_type_ids, sep_index, seq_mask, split, labels=None,
                **kwargs):
        # seq_transformer = batch_size x max_seq_length (padded) : sentence
        sep_index_max = torch.max(sep_index)
        predictions = []
        # sel = random.randint(0, input_ids.size(0) - 1)
        for j in range(input_ids.size(0)):
            if j == 0:
                inp_zero = torch.stack([input_ids[j][i, :sep_index_max.item()] for i in range(sep_index.size(0))])
                att_zero = torch.stack([attention_mask[j][i, :sep_index_max.item()] for i in range(sep_index.size(0))])
                tok_type_zero = torch.stack(
                    [token_type_ids[j][i, :sep_index_max.item()] for i in range(sep_index.size(0))])
                if not self.finetune:
                    with torch.no_grad():
                        words_out = \
                            self.bert(input_ids=inp_zero, attention_mask=att_zero, token_type_ids=tok_type_zero)[0]
                else:
                    words_out = self.bert(input_ids=inp_zero, attention_mask=att_zero, token_type_ids=tok_type_zero)[0]

                pooled_out = self.drop(words_out)
                logits = self.linear_zero(pooled_out)
                predictions.append(logits)
            else:
                if not self.finetune:
                    with torch.no_grad():
                        words_out = self.bert(input_ids=input_ids[j], attention_mask=attention_mask[j],
                                              token_type_ids=token_type_ids[j])[0]
                else:
                    words_out = self.bert(input_ids=input_ids[j], attention_mask=attention_mask[j],
                                          token_type_ids=token_type_ids[j])[0]

                words_out = torch.stack([words_out[i, :sep_index_max.item(), :] for i in range(words_out.size(0))])

                pooled_out = self.drop(words_out)
                logits = self.linear(pooled_out)

                predictions.append(logits)
            # predictions_zero.append(logits[:,:, 0])

        predictions = torch.stack(predictions)
        predictions = predictions.transpose(0, 1).transpose(1, 2).squeeze(3)

        logits = self.softmax(predictions)

        loss = 0
        if labels is not None:
            labels = torch.stack([labels[i, :sep_index_max.item()] for i in range(labels.size(0))])
            loss_fct = CrossEntropyLoss(
                weight=self.class_weight if split.item() == 0 else torch.FloatTensor([1] * logits.size(2)).to(device))
            active_logits = logits.view(-1, input_ids.size(0))
            active_labels = labels.view(-1)
            loss = loss_fct(active_logits, active_labels)

        return logits, loss

# ini di-comment
# class BertTaggerMultiClass(BertPreTrainedModel):
# -----------------------------------------------------------------------------------------------------
# tambahan
class BertTaggerMultiClass(torch.nn.Module):
# -------------------------------------------------------------------------------------
    '''
   Use plain Bert Model for Textual Inference
   see https://github.com/huggingface/pytorch-pretrained-BERT/blob/ee0308f79ded65dac82c53dfb03e9ff7f06aeee4/pytorch_pretrained_bert/modeling.py#L938
   Small changes to the model described in the paper: max pooling over both class representations and negative representation from independent encoding -- resulted in slightly better results.
  '''

    # ini di-comment
    # def __init__(self, config):

    #     super().__init__(config)

    #     self.bert = BertModel(
    #         config)  # from_pretrained(config.finetuning_task['model_name'], output_hidden_states = config.output_hidden_states, output_attentions = config.output_attentions)
    #     self.num_labels = config.finetuning_task['num_labels']  # 11#4#11#4#11#11
    #     self.drop = torch.nn.Dropout(config.finetuning_task['dropout_prob'])
    #     self.bert_output_size = config.hidden_size
    #     self.linear = torch.nn.Linear(self.bert_output_size, 1)  # Number of classes 2
    #     #self.linear_zero = torch.nn.Linear(self.num_labels * self.bert_output_size, 1)  # Number of classes 2
    #     self.linear_zero2 = torch.nn.Linear(self.bert_output_size, 1)  # Number of classes 2
    #     self.linear_zero3 = torch.nn.Linear(self.bert_output_size, 1)  # Number of classes 2
    #     self.softmax = torch.nn.LogSoftmax(dim=2)
    #     self.finetune = config.finetuning_task['transformer_finetune']
    #     self.use_symbols = False
    #     self.dataset = config.finetuning_task['dataset']
    #     #self.class_weight = [0.1 if self.dataset == 'medmentions' else 0.01] + [1] * (
    #     #        self.num_labels - 1)  # 0.01, 1 1 1 1 #0.1 for medmentions, ontonotes #FOR MEDMENTIONS use 0.1
    #     #self.class_weight = torch.FloatTensor(self.class_weight).to(device)
    #     # self.device = 'cpu' if config.finetuning_task['no_cuda'] else 'cuda:0'
    #     self.description_mode = config.finetuning_task['description_mode']
    #     self.dataset = config.finetuning_task['dataset']
    #     self.filter_classes = config.finetuning_task['filter_classes']

    #     self.init_weights()
    # -------------------------------------------------------------------------------------
    # tambahan
    def __init__(self, encoder, config):
        super().__init__()
        # Pretrained backbone
        self.bert = encoder

        self.num_labels = config.finetuning_task['num_labels']
        # Bobot khusus untuk kelas NEG
        self.neg_weight = float(
            config.finetuning_task["neg_weight"]
        )

        self.drop = torch.nn.Dropout(
            config.finetuning_task['dropout_prob']
        )
        # Hidden size mengikuti backbone yang dipilih
        self.bert_output_size = (
            config.finetuning_task['hidden_size']
        )
        # Cross-Encoder projection heads
        self.linear = torch.nn.Linear(
            self.bert_output_size, 1
        )
        self.linear_zero2 = torch.nn.Linear(
            self.bert_output_size, 1
        )
        self.linear_zero3 = torch.nn.Linear(
            self.bert_output_size, 1
        )
        self.softmax = torch.nn.LogSoftmax(dim=2)
        self.finetune = config.finetuning_task['transformer_finetune']
        self.use_symbols = False
        self.dataset = config.finetuning_task['dataset']
        self.description_mode = config.finetuning_task['description_mode']
        self.filter_classes = config.finetuning_task['filter_classes']
    # -------------------------------------------------------------------------------------

    # def forward(self, *args, input_ids, attention_mask, token_type_ids, sep_index, seq_mask, split, labels=None,
    #             **kwargs):
    #     # seq_transformer = batch_size x max_seq_length (padded) : sentence
    #     sep_index_max = torch.max(sep_index)
    #     predictions = []
    #     predictions_zero = []
    #     predictions_zero_base = []

    #     from transformers import BertTokenizer

    #     # Load the pre-trained BERT tokenizer (cased)
    #     tokenizer = BertTokenizer.from_pretrained('bert-base-cased')

    #     # Convert token IDs back to tokens
        
    #     # with open("prova_out2.txt", 'a') as f:
    #     #     f.write(f"***************************************************************\n")
    #     #     f.write(f"sep index: {sep_index}\n")
    #     #     f.write(f"input ids size: {input_ids.size()}\n")
    #     #     f.write(f"LEN input ids: {len(input_ids)}\n")
    #     #     f.write(f"sep_index size: {sep_index.size(0)}\n")
    #     #     f.write(f"sep index max: {sep_index_max.item()}")
    #     for j in range(input_ids.size(0)):
    #         if j == 0:
    #             # with open("prova_out2.txt", 'a') as f:
    #             #     tokens = tokenizer.convert_ids_to_tokens(input_ids[0][0])  # Convert tensor to list
    #             #     f.write(str(tokens) + '\n')  # Write the tokens to the file
    #             #     f.write(f"\n#### STOP 1  ####\n")
    #             #     token_ids_slice = input_ids[0][0, :sep_index_max.item()]  # Convert tensor slice to list
    #             #     tokens = tokenizer.convert_ids_to_tokens(token_ids_slice)  # Convert token IDs to tokens
    #             #     f.write("i: 1")
    #             #     f.write(str(tokens) + "\n")  # Write the tokens to the file
    #             #     token_ids_slice = input_ids[0][1, :sep_index_max.item()]
    #             #     tokens = tokenizer.convert_ids_to_tokens(token_ids_slice)  # Convert token IDs to tokens
    #             #     f.write("i: 2")
    #             #     f.write(str(tokens) + "\n")
    #             #     f.write(f"\n#### STOP 2####\n")
    #             inp_zero = torch.stack([input_ids[j][i, :sep_index_max.item()] for i in range(sep_index.size(0))])
    #             att_zero = torch.stack([attention_mask[j][i, :sep_index_max.item()] for i in range(sep_index.size(0))])
    #             tok_type_zero = torch.stack(
    #                 [token_type_ids[j][i, :sep_index_max.item()] for i in range(sep_index.size(0))])
    #             if not self.finetune:
    #                 with torch.no_grad():
    #                     words_out = \
    #                         self.bert(input_ids=inp_zero, attention_mask=att_zero, token_type_ids=tok_type_zero)[0]
    #             else:
    #                 words_out = self.bert(input_ids=inp_zero, attention_mask=att_zero, token_type_ids=tok_type_zero)[0]

    #             pooled_out = self.drop(words_out)
    #             logits = self.linear_zero3(pooled_out)
    #             predictions_zero_base.append(logits)
    #         else:
    #             if not self.finetune:
    #                 with torch.no_grad():
    #                     words_out = self.bert(input_ids=input_ids[j], attention_mask=attention_mask[j],
    #                                           token_type_ids=token_type_ids[j])[0]
    #             else:
    #                 words_out = self.bert(input_ids=input_ids[j], attention_mask=attention_mask[j],
    #                                       token_type_ids=token_type_ids[j])[0]  # res, layer_out

    #             words_out = torch.stack([words_out[i, :sep_index_max.item(), :] for i in range(words_out.size(0))])
    #             pooled_out = self.drop(words_out)
    #             predictions_zero.append(self.linear_zero2(pooled_out))
    #             logits = self.linear(pooled_out)
    #             predictions.append(logits)

    # tambahan
    def encode(
        self,
        input_ids,
        attention_mask,
        token_type_ids=None
    ):
        encoder_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }

        # Hanya kirim token_type_ids jika encoder mendukungnya
        import inspect

        forward_parameters = inspect.signature(
            self.bert.forward
        ).parameters

        if (
            token_type_ids is not None
            and "token_type_ids" in forward_parameters
        ):
            encoder_inputs["token_type_ids"] = token_type_ids

        max_positions = getattr(
            self.bert.config,
            "max_position_embeddings",
            None
        )
        if max_positions is not None:
            effective_limit = int(max_positions)

            model_type = getattr(
                self.bert.config,
                "model_type",
                ""
            )
            if model_type in {"roberta", "xlm-roberta"}:
                embeddings = getattr(
                    self.bert,
                    "embeddings",
                    None
                )
                position_embeddings = getattr(
                    embeddings,
                    "position_embeddings",
                    None
                )
                padding_idx = getattr(
                    position_embeddings,
                    "padding_idx",
                    None
                )
                if padding_idx is None:
                    padding_idx = getattr(
                        self.bert.config,
                        "pad_token_id",
                        None
                    )
                if padding_idx is None:
                    raise ValueError(
                        "Padding index posisi RoBERTa "
                        "tidak ditemukan."
                    )
                effective_limit -= int(padding_idx) + 1
            if input_ids.size(1) > effective_limit:
                raise ValueError(
                    f"Panjang input {input_ids.size(1)} "
                    f"melebihi batas efektif {effective_limit} "
                    f"untuk backbone {model_type}."
                )
        outputs = self.bert(**encoder_inputs)
        return outputs.last_hidden_state

    def forward(self, *args, input_ids, attention_mask, token_type_ids, sep_index, seq_mask, split, labels=None, **kwargs):
        predictions = []
        predictions_zero = []
        predictions_zero_base = []
        
        # Find the maximum sep_index for padding purposes
        sep_index_max = torch.max(sep_index).item()

        # tambahan
        # Validasi bahwa seq_mask sesuai dengan sep_index.
        expected_seq_mask = (
            torch.arange(
                sep_index_max,
                device=sep_index.device
            ).unsqueeze(0)
            < sep_index.unsqueeze(1)
        )

        if seq_mask is not None:
            actual_seq_mask = seq_mask[:, :sep_index_max].bool()

            if not torch.equal(actual_seq_mask, expected_seq_mask):
                raise ValueError(
                    "seq_mask tidak sesuai dengan sep_index."
                )
                # ----------------------------------------------------------
        
        for j in range(input_ids.size(0)):
            if j == 0:
                # Truncate each sequence at its own SEP, then pad to max length
                truncated_inputs = []
                truncated_attention = []
                truncated_token_types = []
                
                for i in range(sep_index.size(0)):
                    # Truncate at individual SEP position
                    seq_len = sep_index[i].item()

                    # INI DI-COMMENT
                    # Get truncated sequences
                    # inp_seq = input_ids[j][i, :seq_len]
                    # att_seq = attention_mask[j][i, :seq_len]
                    # ini di-comment
                    # tok_seq = token_type_ids[j][i, :seq_len]
                    # ---------------------------------------------------------------------------------------------------------
                    
                    # ini di-comment
                    # Pad to max length
                    # pad_len = sep_index_max - seq_len
                    # if pad_len > 0:
                        # Pad with appropriate tokens (0 for input_ids and token_type_ids, 0 for attention_mask)
                        # inp_seq = torch.cat([inp_seq, torch.zeros(pad_len, dtype=inp_seq.dtype, device=inp_seq.device)])
                        # att_seq = torch.cat([att_seq, torch.zeros(pad_len, dtype=att_seq.dtype, device=att_seq.device)])
                        # tok_seq = torch.cat([tok_seq, torch.zeros(pad_len, dtype=tok_seq.dtype, device=tok_seq.device)])
                    # ---------------------------------------------------------------------------------------------------------

                #     truncated_inputs.append(inp_seq)
                #     truncated_attention.append(att_seq)
                #     truncated_token_types.append(tok_seq)
                
                # inp_zero = torch.stack(truncated_inputs)
                # att_zero = torch.stack(truncated_attention)
                # tok_type_zero = torch.stack(truncated_token_types)
                
                # ini di-comment
                # if not self.finetune:
                #     with torch.no_grad():
                #         words_out = self.bert(input_ids=inp_zero, attention_mask=att_zero, token_type_ids=tok_type_zero)[0]
                # else:
                #     words_out = self.bert(input_ids=inp_zero, attention_mask=att_zero, token_type_ids=tok_type_zero)[0]
                # ---------------------------------------------------------------------------------------------------------
                
                # pooled_out = self.drop(words_out)
                # logits = self.linear_zero3(pooled_out)
                # predictions_zero_base.append(logits)
                # ---------------------------------------------------------------------------------------------------------
                # Encode full NEG candidate (sentence + NEG description)
                candidate_token_type_ids = (
                    token_type_ids[j]
                    if token_type_ids is not None
                    else None
                )

                if not self.finetune:
                    with torch.no_grad():
                        words_out = self.encode(
                            input_ids=input_ids[j],
                            attention_mask=attention_mask[j],
                            token_type_ids=candidate_token_type_ids
                        )
                else:
                    words_out = self.encode(
                        input_ids=input_ids[j],
                        attention_mask=attention_mask[j],
                        token_type_ids=candidate_token_type_ids
                    )

                # Extract sentence-side representations only
                truncated_words = []

                for i in range(words_out.size(0)):
                    seq_len = sep_index[i].item()
                    word_seq = words_out[i, :seq_len, :]

                    pad_len = sep_index_max - seq_len

                    if pad_len > 0:
                        padding = torch.zeros(
                            pad_len,
                            word_seq.size(1),
                            dtype=word_seq.dtype,
                            device=word_seq.device
                        )

                        word_seq = torch.cat(
                            [word_seq, padding],
                            dim=0
                        )

                    truncated_words.append(word_seq)

                words_out = torch.stack(truncated_words)

                pooled_out = self.drop(words_out)
                logits = self.linear_zero3(pooled_out)
                predictions_zero_base.append(logits)
                # TAMBAHAN
                # ---------------------------------------------------------------------------------------------------------
            else:
                # ini di-comment
                # if not self.finetune:
                #     with torch.no_grad():
                #         words_out = self.bert(input_ids=input_ids[j], attention_mask=attention_mask[j],
                #                             token_type_ids=token_type_ids[j])[0]
                # else:
                #     words_out = self.bert(input_ids=input_ids[j], attention_mask=attention_mask[j],
                #                         token_type_ids=token_type_ids[j])[0]
                # ---------------------------------------------------------------------------------------------------------
                # tambahan
                candidate_token_type_ids = (
                    token_type_ids[j]
                    if token_type_ids is not None
                    else None
                )

                if not self.finetune:
                    with torch.no_grad():
                        words_out = self.encode(
                            input_ids=input_ids[j],
                            attention_mask=attention_mask[j],
                            token_type_ids=candidate_token_type_ids
                        )
                else:
                    words_out = self.encode(
                        input_ids=input_ids[j],
                        attention_mask=attention_mask[j],
                        token_type_ids=candidate_token_type_ids
                    )
                # ---------------------------------------------------------------------------------------------------------

                # Truncate each sequence at its own SEP position and pad
                truncated_words = []
                for i in range(words_out.size(0)):
                    seq_len = sep_index[i].item()
                    word_seq = words_out[i, :seq_len, :]
                    
                    # Pad to max length
                    pad_len = sep_index_max - seq_len
                    if pad_len > 0:
                        padding = torch.zeros(pad_len, word_seq.size(1), dtype=word_seq.dtype, device=word_seq.device)
                        word_seq = torch.cat([word_seq, padding], dim=0)
                    
                    truncated_words.append(word_seq)
                
                words_out = torch.stack(truncated_words)
                pooled_out = self.drop(words_out)
                predictions_zero.append(self.linear_zero2(pooled_out))
                logits = self.linear(pooled_out)
                predictions.append(logits)

        # ini di-comment
        # random.shuffle(predictions_zero)
        # ---------------------------------------------------------------------------------------------------------
        # tambahan
        # Periksa jumlah baseline dan kandidat positif
        expected_positive_candidates = input_ids.size(0) - 1

        if len(predictions_zero_base) != 1:
            raise ValueError(
                f"Harus ada 1 baseline NEG, "
                f"ditemukan {len(predictions_zero_base)}."
            )

        if len(predictions_zero) != expected_positive_candidates:
            raise ValueError(
                f"Jumlah kandidat NEG tidak sesuai. "
                f"Expected positive candidates: {expected_positive_candidates}, "
                f"Actual: {len(predictions_zero)}."
            )
        # Periksa jumlah kandidat positif
        if len(predictions) != expected_positive_candidates:
            raise ValueError(
                f"Jumlah kandidat positif salah. "
                f"Expected: {expected_positive_candidates}, "
                f"Actual: {len(predictions)}."
            )
        # ---------------------------------------------------------------------------------------------------------
        predictions_zero = torch.stack(predictions_zero_base + predictions_zero)  # .transpose(0,1).transpose(1,2)
        predictions_zero = predictions_zero.transpose(0, 1).transpose(1, 2)
        predictions_zero = predictions_zero.contiguous().view(predictions_zero.size(0), predictions_zero.size(1), -1)

        predictions_zero = torch.max(predictions_zero, dim=2)[0].unsqueeze(2)

        predictions = torch.stack(predictions)
        predictions = predictions.transpose(0, 1).transpose(1, 2).squeeze(3)

        # logits = self.softmax(torch.cat((predictions_zero, predictions), dim =2))
        logits = torch.cat((predictions_zero, predictions), dim=2)

        loss = 0

        # if labels is not None:
        #     #labels = torch.stack([labels[i, :sep_index_max.item()] for i in range(labels.size(0))])
        #     labels = torch.stack([labels[i, :sep_index[i].item()] for i in range(labels.size(0))])
        
        # ini di-comment
        # if labels is not None:
        #     # Truncate each label sequence at its own SEP position and pad
        #     truncated_labels = []
        #     for i in range(labels.size(0)):
        #         seq_len = sep_index[i].item()
        #         label_seq = labels[i, :seq_len]
                
        #         # Pad to max length (use -100 or 0 for padding, depending on your loss function)
        #         pad_len = sep_index_max - seq_len
        #         if pad_len > 0:
        #             # Use -100 for CrossEntropyLoss to ignore padded positions, or 0 if that's your "no label" class
        #             padding_value = -100  # or 0, depending on your setup
        #             padding = torch.full((pad_len,), padding_value, dtype=label_seq.dtype, device=label_seq.device)
        #             label_seq = torch.cat([label_seq, padding], dim=0)
                
        #         truncated_labels.append(label_seq)
            
        #     labels = torch.stack(truncated_labels)
            # --------------------------------------------------------------------------------------------------------

            # ini di-comment
            # neg_weight = (labels != 0).sum()/((labels != 0).sum()+(labels == 0).sum())
            # ---------------------------------------------------------------------------------------
            # tambahan
        if labels is not None:
            # Truncate labels berdasarkan SEP masing-masing kalimat
            truncated_labels = []

            for i in range(labels.size(0)):
                seq_len = sep_index[i].item()
                label_seq = labels[i, :seq_len]

                pad_len = sep_index_max - seq_len

                if pad_len > 0:
                    padding = torch.full(
                        (pad_len,),
                        -100,
                        dtype=label_seq.dtype,
                        device=label_seq.device
                    )
                    label_seq = torch.cat([label_seq, padding])

                truncated_labels.append(label_seq)

            labels = torch.stack(truncated_labels)

            # Semua posisi valid harus memiliki label, dan semua padding
            # harus menggunakan ignore_index=-100.
            valid_positions = expected_seq_mask

            if not torch.all(labels[valid_positions] != -100):
                raise ValueError(
                    "Ditemukan label -100 pada posisi token yang valid."
                )

            if not torch.all(labels[~valid_positions] == -100):
                raise ValueError(
                    "Padding label tidak seluruhnya menggunakan -100."
                )

            # Pastikan posisi padding tidak ikut dihitung dalam loss
            for i in range(labels.size(0)):
                valid_length = sep_index[i].item()

                if not torch.all(labels[i, :valid_length] != -100):
                    raise ValueError(
                        f"Label valid tidak sesuai pada sample {i}."
                    )

                if not torch.all(labels[i, valid_length:] == -100):
                    raise ValueError(
                        f"Padding label tidak diabaikan pada sample {i}."
                    )

            # Hitung bobot kelas NEG
            class_weight = torch.ones(
                logits.size(2),
                dtype=logits.dtype,
                device=logits.device
            )

            class_weight[0] = self.neg_weight

            if split.item() == 0:
                weights = class_weight
            else:
                weights = torch.ones_like(class_weight)

            loss_fct = CrossEntropyLoss(
                weight=weights,
                ignore_index=-100
            )

            # Hitung objective hanya pada token teks, tanpa CLS/BOS dan padding.
            loss_positions = expected_seq_mask.clone()
            loss_positions[:, 0] = False

            if not torch.any(loss_positions):
                raise ValueError("Tidak ada token teks untuk menghitung loss.")

            active_logits = logits[loss_positions]
            active_labels = labels[loss_positions]

            loss = loss_fct(active_logits, active_labels)

        return logits, loss
            # ---------------------------------------------------------------------------------------
            
            # with open("prova_out2.txt", 'a') as f:
            #     f.write(f"Neg weights: {neg_weight}")
            #     f.write("\n")

            # ini di-comment
            # class_weight = [neg_weight] + [1.0]*(logits.size(2)-1)
            # class_weight = torch.FloatTensor(class_weight).to(device)
            # weights = class_weight if split.item() == 0 else torch.FloatTensor([1] * logits.size(2)).to(device)

            # loss_fct = CrossEntropyLoss(weight=weights)
            # --------------------------------------------------------------------------------------------------------
            # loss_fct = CrossEntropyLoss()

# ini di-comment
        #     active_logits = logits.view(-1, logits.size(2))
        #     active_labels = labels.view(-1)
        #     loss = loss_fct(active_logits, active_labels)

        # return logits, loss
# --------------------------------------------------------------------------------------------------------


class BertTaggerMultiClassDescription(BertPreTrainedModel):

    def __init__(self, config):

        super().__init__(config)

        self.bert = BertModel(
            config)  # from_pretrained(config.finetuning_task['model_name'], output_hidden_states = config.output_hidden_states, output_attentions = config.output_attentions)
        self.num_labels = config.finetuning_task['num_labels']
        self.drop = torch.nn.Dropout(config.finetuning_task['dropout_prob'])
        self.bert_output_size = config.hidden_size
        self.linear = torch.nn.Linear(self.bert_output_size, self.num_labels)  # Number of classes 2
        self.softmax = torch.nn.LogSoftmax(dim=2)
        self.finetune = config.finetuning_task['transformer_finetune']
        self.use_symbols = False
        self.dataset = config.finetuning_task['dataset']
        self.class_weight = [0.1 if self.dataset == 'medmentions' else 0.01] + [1] * (
                self.num_labels - 1)  # 0.01, 2 OntoNotes 0.01 medMentions
        self.class_weight = torch.FloatTensor(self.class_weight).to(device)

        # self.device = 'cpu' if config.finetuning_task['no_cuda'] else 'cuda:0'
        self.description_mode = config.finetuning_task['description_mode']
        self.dataset = config.finetuning_task['dataset']
        self.filter_classes = config.finetuning_task['filter_classes']

        self.init_weights()

    def forward(self, *args, input_ids, attention_mask, token_type_ids,
                sep_index, seq_mask, split, labels=None, **kwargs):
        # seq_transformer = batch_size x max_seq_length (padded) : sentence
        sep_index_max = torch.max(sep_index)
        predictions = []
        # sel = random.randint(0, input_ids.size(0) - 1)
        for i in range(input_ids.size(0)):
            if not self.finetune:
                with torch.no_grad():
                    words_out = self.bert(input_ids=input_ids[i], attention_mask=attention_mask[i],
                                          token_type_ids=token_type_ids[i])[0]
            else:
                words_out = \
                    self.bert(input_ids=input_ids[i], attention_mask=attention_mask[i],
                              token_type_ids=token_type_ids[i])[0]

            words_out = torch.stack([words_out[i, :sep_index_max.item(), :] for i in range(words_out.size(0))])

            pooled_out = self.drop(words_out)
            logits = self.linear(pooled_out)
            predictions.append(logits[:, :, 1])

        # print(torch.stack(predictions).size())
        logits = self.softmax(torch.stack(predictions).transpose(0, 1).transpose(1, 2))
        # logits = self.softmax(torch.stack(predictions).transpose(0,3).squeeze(0))

        # print(logits.size())

        loss = 0
        if labels is not None:
            labels = torch.stack([labels[i, :sep_index_max.item()] for i in range(labels.size(0))])
            loss_fct = CrossEntropyLoss(
                weight=self.class_weight if split.item() == 0 else torch.FloatTensor([1] * logits.size(2)).to(device))
            active_logits = logits.view(-1, input_ids.size(0))
            active_labels = labels.view(-1)
            loss = loss_fct(active_logits, active_labels)

        return logits, loss


class BertTagger(BertPreTrainedModel):

    def __init__(self, config):

        super().__init__(config)

        self.bert = BertModel(
            config)  # from_pretrained(config.finetuning_task['model_name'], output_hidden_states = config.output_hidden_states, output_attentions = config.output_attentions)
        self.num_labels = config.finetuning_task['num_labels']
        self.drop = torch.nn.Dropout(config.finetuning_task['dropout_prob'])
        self.bert_output_size = config.hidden_size
        self.linear = torch.nn.Linear(self.bert_output_size, self.num_labels)  # Number of classes 2
        self.softmax = torch.nn.LogSoftmax(dim=2)
        self.finetune = config.finetuning_task['transformer_finetune']
        self.dataset = config.finetuning_task['dataset']
        self.class_weight = [0.1 if self.dataset == 'medmentions' else 0.01, 1]  # 0.01, 2
        self.class_weight = torch.FloatTensor(self.class_weight).to(device)

        self.init_weights()

    def forward(self, *args, input_ids, attention_mask, token_type_ids,
                labels=None, **kwargs):
        # seq_transformer = batch_size x max_seq_length (padded) : sentence
        if not self.finetune:
            with torch.no_grad():
                word_out = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)[
                    0]
        else:
            word_out = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)[0]

        pooled_out = self.drop(word_out)
        logits = self.softmax(self.linear(word_out))

        loss = 0
        if labels is not None:
            loss_fct = CrossEntropyLoss(weight=self.class_weight)
            # Only keep active parts of the loss
            if attention_mask is not None:
                active_loss = attention_mask.view(-1) == 1
                active_loss2 = token_type_ids.view(-1) == 0
                # print(torch.mul(active_loss, active_loss2))
                active_logits = logits.view(-1, self.num_labels)
                active_labels = torch.where(
                    torch.mul(active_loss, active_loss2), labels.view(-1),
                    torch.tensor(loss_fct.ignore_index).type_as(labels)
                )
                loss = loss_fct(active_logits, active_labels)
            else:
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        return logits, loss
