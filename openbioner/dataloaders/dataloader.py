""" Prepares the data given in BIO format for respective models and the respective task, i.e. transformer or LSTM"""
import itertools
import logging
import math
import os
# tambahan
import tempfile
# ------------------------------------------------------------------------
import pickle
import sys
from collections import Counter
# ini di-comment
# from random import random
# -----------------------------------------------------------------------------------------------------
# tambahan
from random import Random, random
# -----------------------------------------------------------------------------------------------------

from torch import is_tensor
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import BertTokenizer

# tambahan
from transformers import AutoTokenizer
from openbioner.backbones.factory import load_backbone_tokenizer
# ------------------------------------------------------------------------

logger = logging.getLogger(__name__)


# tambahan
# satu hasil masking untuk seluruh pasangan deskripsi
class TrainingWindow(list):
    """BIO words plus exact BPE slices and their original word positions."""
    def __init__(self, entries):
        super().__init__(entry[1] for entry in entries)
        self.word_pieces = tuple(tuple(entry[2]) for entry in entries)
        self.source_word_indices = tuple(entry[0] for entry in entries)
        self.word_piece_ranges = tuple(
            (entry[3], entry[3] + len(entry[2])) for entry in entries
        )


def get_word_pieces(sentence, tokenizer):
    cached = getattr(sentence, "word_pieces", None)
    if cached is not None:
        if len(cached) != len(sentence):
            raise ValueError("Mapping kata dan subtoken window tidak sejajar.")
        return cached
    return tuple(tuple(tokenizer.tokenize(word.word)) for word in sentence)


def build_shared_premise(
    sentence,
    tokenizer,
    active_labels,
    probability,
    enabled,
    rng
):
    if not 0.0 <= probability <= 1.0:
        raise ValueError(
            "Probabilitas masking harus berada antara 0 dan 1."
        )

    active_labels = set(active_labels)
    premise = []
    current_type = None
    mask_mention = False

    for word, pieces in zip(sentence, get_word_pieces(sentence, tokenizer)):

        if word.type == "O":
            current_type = None
            mask_mention = False

        else:
            parts = word.type.split("-", 1)

            if len(parts) != 2 or parts[0] not in {"B", "I"}:
                raise ValueError(
                    f"Label BIO tidak valid: {word.type}"
                )

            prefix, entity_type = parts

            if prefix == "I" and entity_type != current_type:
                raise ValueError(
                    "Token I- tidak memiliki awal mention "
                    f"yang sesuai: {word.type}"
                )

            if prefix == "B":
                current_type = entity_type

                mask_mention = (
                    enabled
                    and entity_type in active_labels
                    and rng.random() < probability
                )

        if mask_mention:
            if tokenizer.mask_token is None:
                raise ValueError(
                    "Tokenizer tidak memiliki mask_token."
                )

            premise.extend(
                [tokenizer.mask_token] * len(pieces)
            )

        else:
            premise.extend(pieces)

    return premise

# tambahan -> window khusus training berlabel, menjaga mention utuh
def iter_training_windows(sentence, tokenizer, token_budget):
    if token_budget <= 0:
        raise ValueError("Budget teks harus positif.")

    word_pieces = get_word_pieces(sentence, tokenizer)
    cursor = 0
    entries = []
    used_tokens = 0

    while cursor < len(sentence):
        unit_start = cursor
        tag = sentence[cursor].type

        if tag == "O":
            cursor += 1

        else:
            parts = tag.split("-", 1)

            if len(parts) != 2 or parts[0] != "B":
                raise ValueError(
                    f"Awal unit BIO tidak valid: {tag}"
                )

            entity_type = parts[1]
            cursor += 1

            # Seluruh token lanjutan menjadi satu unit mention.
            while (
                cursor < len(sentence)
                and sentence[cursor].type == f"I-{entity_type}"
            ):
                cursor += 1

        unit = sentence[unit_start:cursor]

        unit_tokens = sum(len(word_pieces[index]) for index in range(unit_start, cursor))

        if tag == "O" and unit_tokens > token_budget:
            # Only oversized non-entity words may cross window boundaries.
            # Reuse the original BPE pieces; do not decode and retokenize them.
            offset = 0
            while offset < unit_tokens:
                if used_tokens == token_budget:
                    window = TrainingWindow(entries)
                    yield window.source_word_indices[0], window
                    entries, used_tokens = [], 0
                room = token_budget - used_tokens
                count = min(room, unit_tokens - offset)
                entries.append((unit_start, unit[0], word_pieces[unit_start][offset:offset + count], offset))
                used_tokens += count
                offset += count
                if used_tokens == token_budget:
                    window = TrainingWindow(entries)
                    yield window.source_word_indices[0], window
                    entries, used_tokens = [], 0
            continue

        if unit_tokens > token_budget:
            raise ValueError(
                f"Satu mention beranotasi memerlukan {unit_tokens} "
                f"subtoken, melebihi budget {token_budget}. "
                "Perlu penyesuaian deskripsi atau strategi "
                "khusus untuk mention panjang."
            )

        if entries and used_tokens + unit_tokens > token_budget:
            window = TrainingWindow(entries)
            yield window.source_word_indices[0], window
            entries, used_tokens = [], 0

        for index in range(unit_start, cursor):
            entries.append((index, sentence[index], word_pieces[index], 0))
        used_tokens += unit_tokens

    if entries:
        window = TrainingWindow(entries)
        yield window.source_word_indices[0], window
# ------------------------------------------

def build_pair_inputs(tokenizer, premise_ids, hypothesis_ids):
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id

    if cls_id is None or sep_id is None:
        raise ValueError(
            "Tokenizer harus memiliki CLS/BOS dan SEP/EOS token ID."
        )
    num_special_tokens = tokenizer.num_special_tokens_to_add(pair=True)

    if num_special_tokens == 3:
        # BERT / CrisisBERT:
        # [CLS] premise [SEP] hypothesis [SEP]
        input_ids = (
            [cls_id]
            + premise_ids
            + [sep_id]
            + hypothesis_ids
            + [sep_id]
        )
        segment_ids = (
            [0] * (len(premise_ids) + 2)
            + [1] * (len(hypothesis_ids) + 1)
        )
    elif num_special_tokens == 4:
        # RoBERTa / CrisisTransformer / BERTweet:
        # <s> premise </s></s> hypothesis </s>
        input_ids = (
            [cls_id]
            + premise_ids
            + [sep_id, sep_id]
            + hypothesis_ids
            + [sep_id]
        )
        segment_ids = [0] * len(input_ids)
    else:
        raise ValueError(
            f"Format pasangan tokenizer tidak dikenali: "
            f"{num_special_tokens} special tokens."
        )
    # Backbone yang tidak menggunakan token_type_ids
    # tetap menerima segment_ids nol sebagai placeholder.
    if "token_type_ids" not in tokenizer.model_input_names:
        segment_ids = [0] * len(input_ids)
    if len(input_ids) != len(segment_ids):
        raise ValueError("Panjang input_ids dan segment_ids tidak cocok.")

    return input_ids, segment_ids
#----------------------------------------------------------------------------------


class InputFeaturesBaseline(object):
    def __init__(self, text, label_id):
        self.text = text
        self.label_id = label_id

    def __str__(self):
        rep = '\n'.join(["Text: " + self.text, "label_id: " + str(self.label_id)])
        return rep


class InputFeatures(object):
    """A single set of features of data."""

    # Adjust for baseline model

    def __init__(self, text, label_id, input_ids=None, input_mask=None, segment_ids=None, entity_index=None,
                 description_type=None, tagging=False, sep_index=None, entity_num=None):
        self.text = text
        self.input_ids = input_ids
        self.input_mask = input_mask
        self.segment_ids = segment_ids
        self.label_id = label_id
        self.entity_index = entity_index
        self.description_type = description_type
        self.entity_num = entity_num
        self.tagging = tagging
        self.sep_index = sep_index

    def __str__(self):
        if not self.tagging:
            rep = '\n'.join(["Text: " + ' '.join(self.text), "input_ids: " + " ".join([str(x) for x in self.input_ids]),
                             "input_mask: " + " ".join([str(x) for x in self.input_mask]),
                             "segment_ids: " + " ".join([str(x) for x in self.segment_ids]),
                             "label_id: " + str(self.label_id), "description_type: " + str(self.description_type),
                             "entity_index: " + str(self.entity_index[0]) + "," + str(self.entity_index[1])])
        else:
            if self.input_mask:
                rep = '\n'.join(
                    ["Text: " + ' '.join(self.text), "input_ids: " + " ".join([str(x) for x in self.input_ids]),
                     "input_mask: " + " ".join([str(x) for x in self.input_mask]),
                     "segment_ids: " + " ".join([str(x) for x in self.segment_ids]),
                     "label_id: " + " ".join(str(x) for x in self.label_id),
                     "description_type: " + str(self.description_type), str("Sep index: " + str(self.sep_index))])
            else:
                rep = '\n'.join(["Text: " + ' '.join(self.text), "label_id: " + " ".join(str(x) for x in self.label_id),
                                 "description_type: " + str(self.description_type)])
        return rep

    def __repr__(self):
        return " ".join(self.text)


class InputFeaturesMultiClass(object):
    """A single set of features of data."""

    def __init__(self, text_list, label_id, labels, label_dict=None, input_ids_list=None, input_mask_list=None,
                 segment_ids_list=None, sep_index=None, entity_index=None, tagging=None):
        self.text_list = text_list
        self.input_ids_list = input_ids_list
        self.input_mask_list = input_mask_list
        self.segment_ids_list = segment_ids_list
        self.label_id = label_id
        self.labels = labels
        self.label_dict = label_dict
        self.sep_index = sep_index
        self.tagging = tagging
        self.entity_index = entity_index

    def __str__(self):
        rep = ""
        if self.tagging:
            for i in range(len(self.text_list)):
                rep += '\n'.join(["Text: " + ' '.join(self.text_list[i]),
                                  "input_ids: " + " ".join([str(x) for x in self.input_ids_list[i]]),
                                  "input_mask: " + " ".join([str(x) for x in self.input_mask_list[i]]),
                                  "segment_ids: " + " ".join([str(x) for x in self.segment_ids_list[i]])])
            rep += '\n'
            rep += '\n'.join(["label_id: " + " ".join(str(x) for x in self.label_id),
                              "labels: " + " ".join(str(x) for x in self.labels),
                              'label_dict: ' + ','.join(str(x) + ":" + str(y) for x, y in self.label_dict.items()),
                              str("Sep index: " + str(self.sep_index))])
        else:
            for i in range(len(self.text_list)):
                rep += '\n'.join(["Text: " + ' '.join(self.text_list[i]),
                                  "input_ids: " + " ".join([str(x) for x in self.input_ids_list[i]]),
                                  "input_mask: " + " ".join([str(x) for x in self.input_mask_list[i]]),
                                  "segment_ids: " + " ".join([str(x) for x in self.segment_ids_list[i]])])
            rep += '\n'
            rep += '\n'.join(["label_id: " + str(self.label_id), str("Sep index: " + str(self.sep_index)),
                              "entity_index: " + str(self.entity_index[0]) + "," + str(self.entity_index[1])])
        return rep

    def __repr__(self):
        return " ".join(self.text_list[0])


class EntityRecognitionMultiClassDataset(Dataset):

    # ini di-comment
    # def __init__(self, args, split, sentences, entity_labels, entity_descriptions, vocabulary=None, vocabulary_inv=None,
    #              all_labels=None, remove_negatives=True):
    # ---------------------------------------------------------------------------------------------------------------------
    # tambahan
    def __init__(
        self,
        args,
        split,
        sentences,
        entity_labels,
        entity_descriptions,
        vocabulary=None,
        vocabulary_inv=None,
        all_labels=None,
        remove_negatives=True,
        active_entity_labels=None
    ):
    # ---------------------------------------------------------------------------------------------------------------------
        # self.tokenizer_name = 'bert-large-uncased'
        # self.tokenizer = BertTokenizer.from_pretrained(self.tokenizer_name)
        self.sentences = sentences
        self.entity_labels = entity_labels
        self.features = []
        self.limit = args.limit
        self.max_seq_length = args.max_sequence_length
        self.dataset = args.dataset
        self.mode = args.mode
        self.model = args.model
        self.split = split
        self.output_dir = args.output_dir
        self.only_keep_relevant_classes = args.only_keep_relevant_classes
        # ini di-comment
        # self.mask_probability = 1 - args.mask_probability  # 0.3
        # ---------------------------------------------------------------------------
        # tambahan
        self.mask_probability = args.mask_probability
        self.mask_seed = getattr(
            args,
            "mask_seed",
            getattr(args, "seed", 42)
        )
        # ---------------------------------------------------------------------------
        self.remove_negatives = remove_negatives

        # tambahan
        self.active_entity_labels = (
            active_entity_labels
            if active_entity_labels is not None
            else [label for label in entity_labels if label != "NEG"]
        )
        # ---------------------------------------------------------------------------------

# ini dijadikan komentar
        # if args.model == 'transformer':
        #     self.tokenizer_name = 'bert-large-cased'
        #     self.tokenizer = BertTokenizer.from_pretrained(self.tokenizer_name)
        #     self.mask_entity_partially = args.mask_entity_partially
        #     self.entity_descriptions = entity_descriptions
        #     self.tokenizer = BertTokenizer.from_pretrained(self.tokenizer_name)
        #     self.max_description_length = args.max_description_length
        #     self.mask_entity_partially = args.mask_entity_partially
        #     self.description_mode = args.entity_descriptions_mode
        #     self.features = self.process_text(sentences, entity_labels, entity_descriptions)
# ------------------------------------------------------------------------------------

        
# tambahan, tokenizer mengikuti backbone yang dipilih
        if args.model == 'transformer':
            self.tokenizer_name = args.backbone
            self.tokenizer = load_backbone_tokenizer(args.backbone)

            self.mask_entity_partially = args.mask_entity_partially
            self.entity_descriptions = entity_descriptions
            self.max_description_length = args.max_description_length
            self.description_mode = args.entity_descriptions_mode

            self.features = self.process_text(
                sentences,
                entity_labels,
                entity_descriptions
            )
# ------------------------------------------------------------------------------------

        else:
            logger.error("Error. No suitable mode found. Aborting...")
            sys.exit()

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        if is_tensor(idx):
            idx = idx.tolist()
        return self.features[idx]

    def get_name(self):
        if self.model == 'transformer':
            return "_".join(
                [self.dataset, self.split, self.mode, self.model, self.tokenizer_name, self.description_mode,
                str(self.max_description_length), str(self.max_seq_length), str(self.mask_entity_partially),
                str(self.mask_probability), str(self.only_keep_relevant_classes)])

    def process_text(self, sentences, entity_labels, entity_descriptions):
        logger.info("Dataloader file {}".format(self.get_name()))
        # Currently ignoring sentences with no named entity of type
        if False:  # not self.limit and os.path.isfile(os.path.join('/tmp', self.get_name())):
            data_file = open(os.path.join('/tmp', self.get_name()), 'rb')
            features = pickle.load(data_file)
        else:
            print("LEN SENTENCES: ", len(sentences))
            print("LABELS: ", entity_labels)
            print("DECRIPTION ", entity_descriptions)
            features = []

            # tambahan
            if "NEG" not in entity_descriptions:
                raise ValueError("Deskripsi NEG tidak ditemukan dalam entity_descriptions.")

            descriptions_for_current_stage = {
                label: entity_descriptions[label]
                for label in ["NEG"] + list(self.active_entity_labels)
            }

            description_lengths = {
                label: len(self.tokenizer.tokenize(description))
                for label, description
                in descriptions_for_current_stage.items()
            }

            too_long = {
                label: length
                for label, length in description_lengths.items()
                if length > self.max_description_length
            }

            if too_long:
                raise ValueError(
                    f"Deskripsi melebihi max_description_length="
                    f"{self.max_description_length}: {too_long}. "
                    "Deskripsi tidak dipotong. "
                    "Periksa budget NER sebelum training."
                )

            max_description_tokens = max(
                description_lengths.values()
            )

            # Format input
            num_special_tokens = self.tokenizer.num_special_tokens_to_add(pair=True)
            max_premise_tokens = (
                self.max_seq_length
                - max_description_tokens
                - num_special_tokens
            )
            if max_premise_tokens <= 0:
                raise ValueError(
                    f"Sequence length terlalu kecil: max_seq_length={self.max_seq_length}, "
                    f"max_description_tokens={max_description_tokens}"
                )
            print("Max description tokens:", max_description_tokens)
            print("Max premise tokens:", max_premise_tokens)
            # ---------------------------------------------------------------------------------------------------

            # ini di-comment
            # for i, sentence in enumerate(tqdm(sentences[:self.limit], desc="Sentence loop")):
            # ---------------------------------------------------------------------------------------------------

            # tambahan
            # siapkan window sebelum filtering dan masking
            prepared_sentences = []

            for source_index, source_sentence in enumerate(
                sentences[:self.limit]
            ):
                if self.split == "train":
                    # Progressive sampling before windowing also skips very
                    # long non-entity-only context that cannot train an active type.
                    has_source_active_entity = any(
                        len(word.type.split("-", 1)) == 2
                        and word.type.split("-", 1)[1] in self.active_entity_labels
                        for word in source_sentence
                    )
                    if self.remove_negatives and not has_source_active_entity:
                        continue
                    windows = iter_training_windows(
                        source_sentence,
                        self.tokenizer,
                        max_premise_tokens
                    )
                else:
                    # Window evaluasi harus ditentukan tanpa gold.
                    token_count = sum(
                        len(self.tokenizer.tokenize(word.word))
                        for word in source_sentence
                    )
                    if token_count > max_premise_tokens:
                        raise ValueError(
                            "Teks evaluasi melebihi budget. "
                            "Perlu window inference tanpa memakai gold "
                            "dan penggabungan prediksi ke teks asli."
                        )
                    windows = [(0, source_sentence)]
                for word_start, window in windows:
                    prepared_sentences.append(
                        (source_index, word_start, window)
                    )

            mask_rng = Random(self.mask_seed)

            for i, (
                source_index,
                window_word_start,
                sentence
            ) in enumerate(
                tqdm(prepared_sentences, desc="Sentence loop")
            ):
            # ----------------------------------------------------------------

                # tambahan
                # Progressive entity sampling:
                has_active_entity = any(
                    len(word.type.split("-", 1)) == 2
                    and word.type.split("-", 1)[1] in self.active_entity_labels
                    for word in sentence
                )

                if self.remove_negatives and not has_active_entity:
                    continue
                # ----------------------------------------------------------------
                tokenized_text_list = []
                segment_ids_list = []
                input_ids_list = []
                input_mask_list = []
                # ini di-comment
                # do_mask = random()
                # --------------------------------------------------------------
                mask_prob = self.mask_probability

                # tambahan
                candidate_descriptions = {
                    entity_type: entity_descriptions[entity_type]
                    for entity_type in self.active_entity_labels
                    if entity_type in entity_descriptions
                }

                missing_descriptions = [
                    entity_type
                    for entity_type in self.active_entity_labels
                    if entity_type not in entity_descriptions
                ]

                if missing_descriptions:
                    raise ValueError(
                        f"Deskripsi tidak ditemukan untuk entity types: "
                        f"{missing_descriptions}"
                    )

                if not candidate_descriptions:
                    raise ValueError(
                        f"Tidak ada deskripsi untuk active_entity_labels: "
                        f"{self.active_entity_labels}"
                    )
                # satu hasil masking untuk seluruh kandidat
                shared_premise = build_shared_premise(
                    sentence=sentence,
                    tokenizer=self.tokenizer,
                    active_labels=self.active_entity_labels,
                    probability=self.mask_probability,
                    enabled=(
                        self.split == "train"
                        and self.mask_entity_partially
                    ),
                    rng=mask_rng
                )
                if len(shared_premise) > max_premise_tokens:
                    raise ValueError(
                        f"Kalimat {i} memerlukan "
                        f"{len(shared_premise)} subtoken teks, "
                        f"sedangkan budget hanya {max_premise_tokens}. "
                        "Perlu windowing agar mention tidak terpotong."
                    )

                # INPUT NEG -> pasangan sentence + NEG description
                neg_description = entity_descriptions["NEG"]

                neg_hypothesis = self.tokenizer.tokenize(neg_description)

                # NEG memakai hasil masking yang sama
                neg_premise = list(shared_premise)


                cls_token = self.tokenizer.cls_token
                sep_token = self.tokenizer.sep_token

                neg_tokens = (
                    [cls_token]
                    + neg_premise
                    + [sep_token, sep_token]
                    + neg_hypothesis
                    + [sep_token]
                )

                neg_premise_ids = self.tokenizer.convert_tokens_to_ids(neg_premise)
                neg_hypothesis_ids = self.tokenizer.convert_tokens_to_ids(neg_hypothesis)

                neg_input_ids, neg_segment_ids = build_pair_inputs(
                    self.tokenizer,
                    neg_premise_ids,
                    neg_hypothesis_ids
                )
                neg_tokens = self.tokenizer.convert_ids_to_tokens(neg_input_ids)
                neg_input_mask = [1] * len(neg_input_ids)

                if len(neg_segment_ids) != len(neg_input_ids):
                    raise ValueError(
                        f"Panjang token_type_ids NEG tidak cocok: "
                        f"{len(neg_segment_ids)} != {len(neg_input_ids)}"
                    )

                tokenized_text_list.append(neg_tokens)
                input_ids_list.append(neg_input_ids)
                segment_ids_list.append(neg_segment_ids)
                input_mask_list.append(neg_input_mask)
                # -----------------------------------------------------------------------------------

                for candidate_entity_type, description in candidate_descriptions.items():
                # ini di--comment
                # for candidate_entity_type, description in entity_descriptions.items():
                    # premise = self.tokenizer.tokenize(' '.join(w.word for w in sentence))
                    # premise = []
                    # text_labels = []
                    # text_labels_b = []
                    # for word in sentence:
                    #     tok = self.tokenizer.tokenize(word.word)
                        # premise += ["[unused1]"] * len(tok) if (
                        #             len(word.type.split('-')) > 1 and word.type.split('-')[1] in entity_labels[
                        #         k] and self.mask_entity_partially and do_mask > mask_prob and self.split == 'train') else tok
                        # text_labels += [word.type] * len(tok) if len(word.type.split('-')) == 1 or word.type.split('-')[
                        #     1] in entity_labels else ["O"] * len(tok)
                        # text_labels_b += [word.type.split('B-')[1]] * len(tok) if len(word.type.split('B-')) > 1 and \
                        #                                                           word.type.split('B-')[
                        #                                                               1] in entity_labels else [
                        #                                                                                            "NEG"] * len(
                        #     tok)
                # ---------------------------------------------------------------------------------------

                    # tambahan
                    # positif memakai hasil masking yang sama
                    premise = list(shared_premise)
                    # ------------------------------------------
                    # ----------------------------------------------------------

                            # ini di-comment
                            # and word.type.split('-')[1] == entity_labels[k]
                            # and self.mask_entity_partially
                            # and do_mask > mask_prob
                            # and self.split == 'train'
                            # ----------------------------------------------------------
                        # ini di-comment
                        # ) else tok

                        # text_labels += [word.type] * len(tok) if (
                        #     len(word.type.split('-')) == 1
                        #     or word.type.split('-')[1] in entity_labels
                        # ) else ["O"] * len(tok)

                        # text_labels_b += [
                        #     word.type.split('B-')[1]
                        # ] * len(tok) if (
                        #     len(word.type.split('B-')) > 1
                        #     and word.type.split('B-')[1] in entity_labels
                        # ) else ["NEG"] * len(tok)
                        # ------------------------------------------------------------------------------------- 
                        # -------------------------------------------------------------------------------------

                    # ini di-comment
                    # if 'B-' + entity_labels[k] not in text_labels and self.only_keep_relevant_classes:
                    #     continue    

                    # if self.remove_negatives and set(text_labels) == set(["O"]):
                    #     break_it = True
                    #     break
                    # -----------------------------------------------------------------------------------------
                    # text_labels = [label.split("-")[1]  if len(label.split("-")) > 1 else label for label in text_labels] if not self.add_iob else text_labels
                    
                    # hypothesis = self.tokenizer.tokenize(description)
                    # diff_descr = len(hypothesis) - self.max_description_length

                    # if diff_descr < 0:
                    #     diff_descr = len(hypothesis)

                    # tokenized_text = ["[CLS]"] + premise + ["[SEP]"] + hypothesis[:diff_descr] + ["[SEP]"]
                    # ini di-comment
                    # hypothesis = self.tokenizer.tokenize(description)
                    # Simply truncate to max_description_length
                    #logger.info(f"MAX DESCRIPTION LENGTH: {self.max_description_length}")
                    # if len(hypothesis) > self.max_description_length:
                    #     logger.info(f"Truncating description too long: {len(hypothesis)}| {hypothesis}")
                    # hypothesis_truncated = hypothesis[:self.max_description_length]t
                    # tokenized_text = ["[CLS]"] + premise + ["[SEP]"] + hypothesis_truncated + ["[SEP]"]
                    # ------------------------------------------------------------------------------------

                    # tambahan
                    hypothesis = self.tokenizer.tokenize(description)
                    # Panjang sudah divalidasi, gunakan seluruh token.
                    hypothesis_truncated = hypothesis
                    # ----------------------------------------------------------------

                    # tambahan
                    cls_token = self.tokenizer.cls_token
                    sep_token = self.tokenizer.sep_token
                    # ----------------------------------------------------------------------------------
                       
                    
                    # ini di-comment
                    # ind_split = tokenized_text.index("[SEP]")
                    # ------------------------------------------------------------------------------------
                    # tambahan
                    # Potong premise sesuai batas panjang yang sudah dihitung.
                    premise = premise[:max_premise_tokens]
                    premise_ids = self.tokenizer.convert_tokens_to_ids(premise)
                    hypothesis_ids = self.tokenizer.convert_tokens_to_ids(
                        hypothesis_truncated
                    )
                    input_ids, segment_ids = build_pair_inputs(
                        self.tokenizer,
                        premise_ids,
                        hypothesis_ids
                    )
                    tokenized_text = self.tokenizer.convert_ids_to_tokens(input_ids)
                    input_mask = [1] * len(input_ids)

                    if len(segment_ids) != len(input_ids):
                        raise ValueError(
                            f"Panjang token_type_ids tidak cocok pada sentence {i}, "
                            f"entity {candidate_entity_type}: "
                            f"{len(segment_ids)} != {len(input_ids)}"
                        )
                    assert len(input_ids) <= self.max_seq_length
                    assert len(input_ids) == len(segment_ids)
                    assert len(input_ids) == len(input_mask)
                    tokenized_text_list.append(tokenized_text)
                    segment_ids_list.append(segment_ids)
                    input_ids_list.append(input_ids)
                    input_mask_list.append(input_mask)
                    # ------------------------------------------------------------------------------------
                    # ini di-comment
                    # remainder = len(tokenized_text) - ind_split
                    # max_input = self.max_seq_length - (remainder + 1)
                    # samples_num = math.ceil(ind_split / max_input)

                    # ind = [0]
                    # if samples_num > 1:
                    #     ind.append(max_input)
                    # else:
                    #     ind.append(ind_split)

                    # for i in range(len(ind) - 1):
                    #     tokenized_text_f = tokenized_text[ind[i]:ind[i + 1]] + tokenized_text[ind_split:]
                    #     segment_ids = ([0] * (ind[i + 1] - ind[i])) + ([1] * remainder)
                        
                    #     input_ids = self.tokenizer.convert_tokens_to_ids(tokenized_text_f)
                    #     # input_mask = ([1] * ind_split) + ([0] * (len(input_ids) - ind_split))

                    #     input_mask_list.append(input_mask)
                    # ------------------------------------------------------------------------------------

                # tambahan
                expected_input_count = 1 + len(candidate_descriptions)
                if len(input_ids_list) != expected_input_count:
                    raise ValueError(
                        f"Jumlah input tidak sesuai pada sentence {i}: "
                        f"{len(input_ids_list)} input, "
                        f"seharusnya {expected_input_count} "
                        f"(1 pasangan NEG + {len(candidate_descriptions)} pasangan positif)"
                    )
                # ----------------------------------------------------------------------------------------

                # # ini di-comment

                # if self.remove_negatives and break_it:
                #     continue

                # text_labels = ["NEG"]
                # for word in sentence:
                #     tok = self.tokenizer.tokenize(word.word)
                #     text_labels += len(tok) * [word.type.split('-')[1]] if len(word.type.split('-')) > 1 and \
                #                                                            word.type.split('-')[
                #                                                                1] in entity_labels else len(tok) * [
                #         'NEG']
                # --------------------------------------------------------------------------------------------------------
                # tambahan
                text_labels = ["NEG"]
                for word, tok in zip(sentence, get_word_pieces(sentence, self.tokenizer)):
                    if len(word.type.split('-')) > 1:
                        entity_type = word.type.split('-')[1]
                    else:
                        entity_type = None
                    if entity_type in self.active_entity_labels:
                        text_labels += len(tok) * [entity_type]
                    else:
                        text_labels += len(tok) * ['NEG']
                # --------------------------------------------------------------------------------------------------------

                # ini di-comment
                # text_labels_ids = [entity_labels.index(label) for label in text_labels]
                # label_dict = {x: entity_labels[x] for x in set(text_labels_ids)}
                # text_labels_ids = text_labels_ids  # CLS Token
                # --------------------------------------------------------------------------------------------------------
                # tambahan
                text_labels = text_labels[:max_premise_tokens + 1]
                # Pemetaan label lokal sesuai urutan kandidat aktif.
                # Indeks 0 selalu NEG.
                local_label_to_id = {
                    "NEG": 0
                }
                for local_idx, entity_type in enumerate(
                    candidate_descriptions.keys(),
                    start=1
                ):
                    local_label_to_id[entity_type] = local_idx
                # Pastikan seluruh kandidat memiliki label global yang valid.
                for entity_type in candidate_descriptions:
                    if entity_type not in entity_labels:
                        raise ValueError(
                            f"Entity type tidak ditemukan dalam entity_labels: {entity_type}"
                        )
                # Konversi label token ke indeks lokal.
                text_labels_ids = []

                for label in text_labels:
                    if label not in local_label_to_id:
                        raise ValueError(
                            f"Label '{label}' tidak ditemukan dalam pemetaan lokal: "
                            f"{local_label_to_id}"
                        )
                    text_labels_ids.append(local_label_to_id[label])
                # Pemetaan mencakup seluruh kandidat aktif.
                label_dict = {
                    idx: label
                    for label, idx in local_label_to_id.items()
                }
                # -------------------------------------------------------------------------------------------------------

                # ini di-comment
                # sep_index = tokenized_text_list[0].index("[SEP]")
                # ------------------------------------------------------------------------------------
                # tambahan
                # Satu token awal CLS/BOS ditambah seluruh subtoken teks.
                sep_index = 1 + len(shared_premise)

                if (
                    len(text_labels) != sep_index
                    or len(text_labels_ids) != sep_index
                ):
                    raise ValueError(
                        f"Label-token tidak sejajar pada window {i}: "
                        f"labels={len(text_labels)}, "
                        f"label_ids={len(text_labels_ids)}, "
                        f"sep_index={sep_index}."
                    )

                reference_prefix = input_ids_list[0][:sep_index]

                for j, ids in enumerate(input_ids_list):
                    if len(ids) <= sep_index:
                        raise ValueError(
                            f"Pasangan {j} pada window {i} "
                            "tidak memiliki separator setelah teks."
                        )
                    if ids[sep_index] != self.tokenizer.sep_token_id:
                        raise ValueError(
                            f"Separator pasangan {j} pada window {i} "
                            "tidak berada pada posisi yang diharapkan."
                        )
                    if ids[:sep_index] != reference_prefix:
                        raise ValueError(
                            f"Premise pasangan {j} pada window {i} "
                            "berbeda dari premise pasangan NEG."
                        )
                    if len(ids) > self.max_seq_length:
                        raise ValueError(
                            f"Input melebihi max_seq_length "
                            f"pada window {i}, pasangan {j}."
                        )
                # ------------------------------------------------------------------------------------
                features.append(InputFeaturesMultiClass(text_list=tokenized_text_list, input_ids_list=input_ids_list,
                                                        input_mask_list=input_mask_list,
                                                        segment_ids_list=segment_ids_list,
                                                        sep_index=sep_index,
                                                        label_dict=label_dict,
                                                        tagging=True,
                                                        label_id=text_labels_ids[:sep_index],
                                                        labels=text_labels[:sep_index]))

                # tambahan -> metadata asal window
                features[-1].source_sentence_index = source_index
                features[-1].window_word_start = window_word_start
                features[-1].gold_word_bio = [
                    word.type for word in sentence
                ]
                features[-1].original_words = [
                    word.word for word in sentence
                ]

                # Mapping untuk posisi CLS/BOS dan subtoken teks.
                subtoken_word_ids = [None]
                source_word_indices = getattr(
                    sentence, "source_word_indices",
                    tuple(range(window_word_start, window_word_start + len(sentence)))
                )
                cached_pieces = get_word_pieces(sentence, self.tokenizer)
                for word_index, word_pieces in enumerate(cached_pieces):
                    source_word_index = source_word_indices[word_index]
                    subtoken_word_ids.extend(
                        [source_word_index] * len(word_pieces)
                    )

                if len(subtoken_word_ids) != sep_index:
                    raise ValueError(
                        f"Mapping subtoken tidak sejajar pada window {i}: "
                        f"mapping={len(subtoken_word_ids)}, "
                        f"sep_index={sep_index}."
                    )

                features[-1].subtoken_word_ids = subtoken_word_ids
                features[-1].source_word_indices = list(source_word_indices)
                features[-1].word_piece_ranges = list(getattr(
                    sentence, "word_piece_ranges",
                    tuple((0, len(pieces)) for pieces in cached_pieces)
                ))
                # -----------------------------------------------------------


            if not self.limit:
                # ini di-comment
                # data_file = open(os.path.join('/tmp', self.get_name()), 'wb')
                # --------------------------------------------------------------------------------
                # tambahan
                cache_dir = os.path.join(tempfile.gettempdir(), "opendisasterner_cache")
                os.makedirs(cache_dir, exist_ok=True)

                cache_path = os.path.join(cache_dir, self.get_name())
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)

                data_file = open(cache_path, 'wb')
                # --------------------------------------------------------------------------------
                pickle.dump(features, data_file)

        #features = [features[0], features[1], features[2], features[4], features[8]]

        # ini di-comment
        # logger.info("Number samples: {}".format(len(features)))
        # logger.info("Example features: {}".format(features[0]))
        # print("Number samples: {}".format(len(features)))
        # print("Example features: {}".format(features[0]))
        # ----------------------------------------------------------------------------------------

        # tambahan
        logger.info("Number samples: {}".format(len(features)))
        print("Number samples:", len(features))

        if not features:
            raise ValueError(
                f"Tidak ada fitur yang berhasil dibuat untuk split '{self.split}'. "
                "Periksa sentences, entity_labels, dan remove_negatives."
            )

        logger.info("Example features: {}".format(features[0]))
        print("Example features:", features[0])
        # ----------------------------------------------------------------------------------------

        # ini di-comment
        # with open(os.path.join(self.output_dir, "processed_text_" + self.split + ".txt"), "w") as f:
        # -----------------------------------------------------------------------------------------------
        # tambahan
        os.makedirs(self.output_dir, exist_ok=True)

        with open(
            os.path.join(
                self.output_dir,
                "processed_text_" + self.split + ".txt"
            ),
            "w",
            encoding="utf-8"
        ) as f:
        # -----------------------------------------------------------------------------------------------
            for element in features[:100]:
                f.write("{}\n".format(element))
        return features


class EntityRecognitionDataset(Dataset):

    def __init__(self, args, split, sentences, entity_labels, entity_descriptions):
        self.tokenizer_name = 'bert-large-cased'
        self.tokenizer = BertTokenizer.from_pretrained(self.tokenizer_name)
        self.sentences = sentences
        self.entity_labels = entity_labels
        self.entity_descriptions = entity_descriptions
        self.features = []
        self.max_description_length = args.max_description_length
        self.limit = args.limit
        self.mask_entity = args.mask_entity
        self.mask_entity_partially = args.mask_entity_partially
        self.max_seq_length = args.max_sequence_length
        self.description_mode = args.entity_descriptions_mode
        self.dataset = args.dataset
        self.mode = args.mode
        self.model = args.model
        self.split = split
        self.output_dir = args.output_dir
        self.add_iob = args.add_iob
        self.only_keep_relevant_classes = args.only_keep_relevant_classes
        # ini di-comment
        # self.mask_probability = 1 - args.mask_probability  # 0.3
        # ---------------------------------------------------------------------------
        # tambahan
        self.mask_probability = args.mask_probability
        # ----------------------------------------------------------------------------

        if args.model == 'transformer':
            self.features = self.process_text(sentences, entity_labels, entity_descriptions)
        else:
            logger.error("Error. No suitable mode found. Aborting...")
            sys.exit()

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        if is_tensor(idx):
            idx = idx.tolist()
        return self.features[idx]

    def get_name(self):
        return "_".join([self.dataset, self.split, self.mode, self.model, self.tokenizer_name, self.description_mode,
                         str(self.max_description_length), str(self.mask_entity), str(self.max_seq_length),
                         str(self.mask_entity_partially), str(self.mask_probability), str(self.add_iob),
                         str(self.only_keep_relevant_classes)])

    def process_text(self, sentences, entity_labels, entity_descriptions):
        logger.info("Dataloader file {}".format(self.get_name()))
        # Currently ignoring sentences with no named entity of type
        if not self.limit and os.path.isfile(os.path.join('/tmp', self.get_name())):
            data_file = open(os.path.join('/tmp', self.get_name()), 'rb')
            features = pickle.load(data_file)
        else:
            features = []

            # tambahan
            if "NEG" not in entity_descriptions:
                raise ValueError("Deskripsi NEG tidak ditemukan dalam entity_descriptions.")

            descriptions_for_current_stage = {
                label: entity_descriptions[label]
                for label in ["NEG"] + list(self.active_entity_labels)
            }

            description_lengths = {
                label: len(self.tokenizer.tokenize(description))
                for label, description
                in descriptions_for_current_stage.items()
            }

            too_long = {
                label: length
                for label, length in description_lengths.items()
                if length > self.max_description_length
            }

            if too_long:
                raise ValueError(
                    f"Deskripsi melebihi max_description_length="
                    f"{self.max_description_length}: {too_long}. "
                    "Deskripsi tidak dipotong. "
                    "Periksa budget NER sebelum training."
                )

            max_description_tokens = max(
                description_lengths.values()
            )
            # Format input
            # <s> premise </s></s> description </s>
            # Empat token khusus: <s>, </s>, </s>, </s>
            # Jumlah special tokens mengikuti format pasangan tokenizer.
            num_special_tokens = self.tokenizer.num_special_tokens_to_add(pair=True)
            max_premise_tokens = (
                self.max_seq_length
                - max_description_tokens
                - num_special_tokens
            )
            if max_premise_tokens <= 0:
                raise ValueError(
                    f"Sequence length terlalu kecil: max_seq_length={self.max_seq_length}, "
                    f"max_description_tokens={max_description_tokens}"
                )
            print("Max description tokens:", max_description_tokens)
            print("Max premise tokens:", max_premise_tokens)
            # ---------------------------------------------------------------------------------------------------

            # ini di-comment
            # for i, sentence in enumerate(tqdm(sentences[:self.limit], desc="Sentence loop")):
            # -------------------------------------------------------------------------------------------
            # tambahan
            # Loop kelas lama, shared masking hanya untuk kelas multiclass.
            for i, sentence in enumerate(tqdm(sentences[:self.limit], desc="Sentence loop")):
            # --------------------------------------------------------------
                for k, description in enumerate(entity_descriptions):
                    premise = self.tokenizer.tokenize(' '.join(w.word for w in sentence))
                    text_labels = [
                        word.type if len(word.type.split('-')) == 1 or word.type.split('-')[1] in entity_labels else "O"
                        for word in sentence]

                    if 'B-' + entity_labels[k] not in text_labels and self.only_keep_relevant_classes:
                        continue

                    if set(text_labels) == set(["O"]):
                        break

                    premise = []
                    text_labels = []
                    mask_prob = self.mask_probability
                    for word in sentence:
                        tok = self.tokenizer.tokenize(word.word)
                        # ini di-comment
                        # premise += ["[unused1]"] * len(tok) if (
                        #             len(word.type.split('-')) > 1 and word.type.split('-')[1] in entity_labels[
                        #         k] and self.mask_entity_partially and random() > mask_prob and self.split == 'train') else tok
                        # text_labels += [word.type] * len(tok) if len(word.type.split('-')) == 1 or word.type.split('-')[
                        #     1] in entity_labels[k] else ["O"] * len(tok)
                        # -----------------------------------------------------------------------------------

                        # tambahan
                        premise += [self.tokenizer.mask_token] * len(tok) if (
                            len(word.type.split('-')) > 1
                            and word.type.split('-')[1] in entity_labels[k]
                            and self.mask_entity_partially
                            and do_mask > mask_prob
                            and self.split == 'train'
                        ) else tok
                        # -------------------------------------------------------------------------------

                    # text_labels = [label.split("-")[1]  if len(label.split("-")) > 1 else label for label in text_labels] if not self.add_iob else text_labels
                    text_labels = [1 if len(label.split("-")) > 1 else 0 for label in
                                   text_labels] if not self.add_iob else text_labels
                    hypothesis = self.tokenizer.tokenize(description)
                    diff_descr = len(hypothesis) - self.max_description_length
                    if diff_descr < 0:
                        diff_descr = len(hypothesis)

                    tokenized_text = ["[CLS]"] + premise + ["[SEP]"] + hypothesis[:diff_descr] + ["[SEP]"]
                    text_labels = [0] + text_labels + [0] + [0 for t in hypothesis[:diff_descr]] + [0]

                    # ini di-comment
                    # ind_split = tokenized_text.index("[SEP]")
                    # ---------------------------------------------------------
                    # tambahan
                    ind_split = tokenized_text.index(sep_token)
                    # --------------------------------------------------------- 
                    remainder = len(tokenized_text) - ind_split
                    max_input = self.max_seq_length - (remainder + 1)

                    samples_num = math.ceil(ind_split / max_input)

                    ind = [0]
                    if samples_num > 1:
                        curr_pos = 0
                        for i in range(samples_num - 1):
                            ind.append(max_input + curr_pos)
                            curr_pos += max_input
                        ind.append((ind_split % max_input) + curr_pos)
                    else:
                        ind.append(ind_split)

                    for i in range(len(ind) - 1):
                        if i > 0:
                            tokenized_text_f = ["[CLS]"] + tokenized_text[ind[i]:ind[i + 1]] + tokenized_text[
                                                                                               ind_split:]
                            text_labels_f = [0] + text_labels[ind[i]:ind[i + 1]] + text_labels[ind_split:]
                            # ini di-comment
                            # segment_ids = ([0] * (ind[i + 1] - ind[i] + 1)) + ([1] * remainder)
                            # ------------------------------------------------------------------------------------
                            # tambahan
                            segment_ids = [0] * len(input_ids)
                            # ------------------------------------------------------------------------------------
                        else:
                            tokenized_text_f = tokenized_text[ind[i]:ind[i + 1]] + tokenized_text[ind_split:]
                            text_labels_f = text_labels[ind[i]:ind[i + 1]] + text_labels[ind_split:]
                            # ini di-comment
                            # segment_ids = ([0] * (ind[i + 1] - ind[i])) + ([1] * remainder)
                            # ------------------------------------------------------------------------------------
                            # tambahan
                            segment_ids = [0] * len(input_ids)
                            # ------------------------------------------------------------------------------------

                        input_ids = self.tokenizer.convert_tokens_to_ids(tokenized_text_f)
                        # input_mask = ([1] * ind_split) + ([0] * (len(input_ids) - ind_split))
                        input_mask = [1] * len(input_ids)

                        assert (len(input_ids) == len(text_labels_f))
                        assert (len(input_ids) == len(segment_ids))
                        assert (len(input_mask) == len(input_ids))
                        assert (len(text_labels_f) == len(input_ids))

                        if i > 0:
                            logger.info("Longer than maximum sequence length.")
                            logger.info(','.join(str(x) for x in tokenized_text_f))
                            logger.info(','.join(str(x) for x in text_labels_f))

                        features.append(InputFeatures(text=tokenized_text_f, input_ids=input_ids,
                                                      input_mask=input_mask,
                                                      segment_ids=segment_ids,
                                                      sep_index=tokenized_text_f.index("[SEP]"),
                                                      description_type=entity_labels[k],
                                                      label_id=text_labels_f,
                                                      tagging=True))

            # tambahan
            feature = features[-1]
            assert len(feature.input_ids_list) == len(entity_descriptions), (
                f"Jumlah pasangan tidak sesuai: "
                f"{len(feature.input_ids_list)} != {len(entity_descriptions)}"
            )

            assert all(
                len(ids) <= self.max_seq_length
                for ids in feature.input_ids_list
            )
            assert all(
                len(ids) == feature.sep_index + 2
                + len(ids) - feature.sep_index - 2
                for ids in feature.input_ids_list
            )
            assert len(feature.label_id) == feature.sep_index
            assert len(feature.labels) == feature.sep_index
            # ---------------------------------------------------------------------------------------------------

            if not self.limit:
                # ini di-comment
                # data_file = open(os.path.join('/tmp', self.get_name()), 'wb')
                # --------------------------------------------------------------------------------
                # tambahan
                cache_dir = os.path.join(tempfile.gettempdir(), "opendisasterner_cache")
                os.makedirs(cache_dir, exist_ok=True)

                cache_path = os.path.join(cache_dir, self.get_name())
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)

                data_file = open(cache_path, 'wb')
                # --------------------------------------------------------------------------------
                pickle.dump(features, data_file)

        logger.info("Number samples: {}".format(len(features)))
        logger.info("Example features: {}".format(str(features[0])))

        with open(os.path.join(self.output_dir, "processed_text_" + self.split + ".txt"), "w") as f:
            for element in features[:100]:
                f.write("{}\n".format(element))
        return features


def build_vocab(sentences):
    """
    Builds a vocabulary mapping from word to index based on the sentences.
    Returns vocabulary mapping and inverse vocabulary mapping.
    """
    # Build vocabulary
    word_counts = Counter(itertools.chain(*sentences))
    # Mapping from index to word
    vocabulary_inv = [x[0] for x in word_counts.most_common()]
    vocabulary_inv = ['PAD', "BND"] + list(sorted(vocabulary_inv))
    # Mapping from word to index    print ml.classes_
    vocabulary = {x: i for i, x in enumerate(vocabulary_inv)}
    # print vocabulary_inv
    return [vocabulary, vocabulary_inv]
