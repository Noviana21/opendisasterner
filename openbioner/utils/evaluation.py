"""Evaluation classes for tagging and classification"""

import logging
from textwrap import indent
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score
from sklearn.metrics import classification_report
import seqeval.metrics

logger = logging.getLogger(__name__)


class evaluator_tagger(object):

    def __init__(self, args, labels, predictions, entity_labels, sep_indicies, texts = None, prediction_probs = None, description_types = None, save_results = False):
        self.args = args
        self.labels = labels
        self.predictions = predictions
        self.entity_labels = entity_labels
        self.sep_indicies = sep_indicies
        self.prediction_probs = prediction_probs
        self.description_types = description_types
        self.texts = texts
        self.scores = {}
        self.scores_chunk = {}
        self.scores_recognition = {}
        self.scores_recognition_chunk = {}
        self.save_results = save_results


        if 'multiclass' in args.mode:
            #texts = [texts[i][1:] for i in range(len(texts))]
            self.evaluate_transformer(args, labels, predictions, entity_labels, sep_indicies, texts)
        else:
            labels, predictions = self.convert_binary_to_types_tagger(labels, predictions, entity_labels, description_types, texts)
            #Map predictions to sentence
            self.evaluate_transformer(args, labels, predictions, entity_labels, sep_indicies, texts)


    def flat_labels(self, labels, predictions):
        labels_flat = [item for sublist in labels for item in sublist]
        predictions_flat = [item for sublist in predictions for item in sublist]
        return labels_flat, predictions_flat

    def evaluate_transformer(self, args, labels, predictions, entity_labels, sep_indicies, texts):
        labels = [[tok for tok in sentence[:sep_indicies[i]]] for i, sentence in enumerate(labels)]
        predictions = [[tok for tok in sentence[:sep_indicies[i]]] for i, sentence in enumerate(predictions)]

        if texts != None:
            labels_no_sub = [[tok for j, tok in enumerate(sentence[:sep_indicies[i]]) if '#' not in texts[i][j]] for i, sentence in enumerate(labels)]
            predictions_no_sub = [[tok for j, tok in enumerate(sentence[:sep_indicies[i]]) if '#' not in texts[i][j]] for i, sentence in enumerate(predictions)]
        else:
            labels_no_sub = labels
            predictions_no_sub = predictions

        #logger.info("######################### CHUNK BASED ####################################")
        # labels_chunk, predictions_chunk = self._convert_to_chunks(labels_no_sub, predictions_no_sub)
        # labels_chunk, predictions_chunk = self.flat_labels(labels_chunk, predictions_chunk)
        # self.scores_chunk =  self._calculate_scores(labels_chunk, predictions_chunk, entity_labels)

        labels_iob, predictions_iob = self._convert_to_iob(labels_no_sub, predictions_no_sub, entity_labels)

        
        with open("./save_predictions_test.txt", "w+") as f:
            d = []
            for l, p, text in zip(labels_iob, predictions_iob, texts):
                d.append({"predictions": p, "labels": l, "text": text})
            import json
            json.dump(d, f, indent=4)

        acc = seqeval.metrics.accuracy_score(labels_iob, predictions_iob)
        f1_macro = seqeval.metrics.f1_score(labels_iob, predictions_iob, average='macro')
        f1_micro = seqeval.metrics.f1_score(labels_iob, predictions_iob, average='micro')
        prec_macro = seqeval.metrics.precision_score(labels_iob, predictions_iob, average='macro')
        prec_micro = seqeval.metrics.precision_score(labels_iob, predictions_iob, average='micro')
        recall_macro = seqeval.metrics.recall_score(labels_iob, predictions_iob, average='macro')
        recall_micro = seqeval.metrics.recall_score(labels_iob, predictions_iob, average='micro')

        self.scores_chunk['per_class'] = {}
        self.scores_chunk['overall'] = {}
        self.scores_chunk['overall']['acc'] = float(acc)
        self.scores_chunk['overall']['f1_macro'] = float(f1_macro)
        self.scores_chunk['overall']['f1_micro'] = float(f1_micro)
        self.scores_chunk['overall']['recall_macro'] = float(recall_macro)
        self.scores_chunk['overall']['recall_micro'] = float(recall_micro)
        self.scores_chunk['overall']['precision_macro'] = float(prec_macro)
        self.scores_chunk['overall']['precision_micro'] = float(prec_micro)

        class_report = seqeval.metrics.classification_report(labels_iob, predictions_iob)
        class_report_dict = seqeval.metrics.classification_report(labels_iob, predictions_iob, output_dict=True)
        for key, value in class_report_dict.items():
            if key not in ['micro avg', 'macro avg', 'weighted avg']:
                self.scores_chunk['per_class'][key] = {}
                for tag, score in value.items():
                    self.scores_chunk['per_class'][key][tag] = float(score)
        logger.info("######################### SPAN LEVEL scores ################################")
        logger.info(class_report)
        logger.info("acc: {}, rec_micro: {}, precision_micro: {}, f1_micro : {}, rec_macro: {}, precision_macro: {}, f1_macro : {}".format(acc, recall_micro, prec_micro, f1_micro, recall_macro, prec_macro, f1_macro))


        #logger.info("######################### EXCLUDE SUBTOKENS ################################")

        labels, predictions = self.flat_labels(labels_no_sub, predictions_no_sub)
        self.scores = self._calculate_scores(labels, predictions, entity_labels)

        return self.scores, self.scores_chunk, self.scores_recognition, self.scores_recognition_chunk

    def id_to_entity(self,labels, predictions):
        label_types = [self.entity_labels[x] for x in labels]
        prediction_types = [self.entity_labels[x] for x in predictions]
        return label_types, prediction_types

    def _calculate_scores(self, labels, predictions, entity_labels, recognition = False):
        scores = {}
        if 'multiclass' not in self.args.mode and not recognition:
            label_types = [entity_labels[x-1] if x > 0 else "NEG" for x in labels]
            prediction_types = [entity_labels[x-1] if x > 0 else "NEG" for x in predictions]
        else:
            label_types = [entity_labels[x] for x in labels]
            prediction_types = [entity_labels[x] for x in predictions]

        # uncomment for score with negative class included
        # scores['acc_w_neg'] = accuracy_score(label_types, prediction_types)
        # scores['recall_micro_w_neg'] = recall_score(label_types, prediction_types, average='micro')
        # scores['precision_micro_w_neg'] =  precision_score(label_types, prediction_types, average='micro')
        # scores['f1_micro_w_neg'] = f1_score(label_types, prediction_types, average='micro')
        # scores['f1_macro_w_neg'] = f1_score(label_types, prediction_types, average='macro')
        
        entity_labels2 = [x for x in entity_labels if x != 'NEG']
        scores['per_class'] = {}
        scores['overall'] = {}
        scores['overall']['acc'] = float(accuracy_score([x for x in label_types if x != 'NEG'], [x for i, x in enumerate(prediction_types) if label_types[i] != 'NEG']))
        scores['overall']['recall_macro'] = float(recall_score(label_types, prediction_types, labels = entity_labels2, average='macro'))
        scores['overall']['recall_micro'] = float(recall_score(label_types, prediction_types, labels = entity_labels2, average='micro'))
        scores['overall']['precision_macro'] =  float(precision_score(label_types, prediction_types, labels = entity_labels2, average='macro'))
        scores['overall']['precision_micro'] =  float(precision_score(label_types, prediction_types, labels = entity_labels2, average='micro'))
        scores['overall']['f1_micro'] = float(f1_score(label_types, prediction_types, labels = entity_labels2, average='micro'))
        scores['overall']['f1_macro'] = float(f1_score(label_types, prediction_types, labels = entity_labels2, average='macro'))
        #class_report = seqeval.metrics.classification_report([[lb] for list_lb in label_types for lb in list_lb], [[pr] for list_pr in prediction_types for pr in list_pr])
        #class_report_dict = seqeval.metrics.classification_report([[lb] for list_lb in label_types for lb in list_lb], [[pr] for list_pr in prediction_types for pr in list_pr], output_dict=True)
        class_report_dict = seqeval.metrics.classification_report([[lb] if lb != 'NEG' else ['O'] for lb in label_types], [[pr] if pr != 'NEG' else ['O'] for pr in prediction_types], output_dict=True)
        class_report = seqeval.metrics.classification_report([[lb] if lb != 'NEG' else ['O'] for lb in label_types], [[pr] if pr != 'NEG' else ['O'] for pr in prediction_types])
        for key, value in class_report_dict.items():
            
            if key not in ['micro avg', 'macro avg', 'weighted avg']:
                scores['per_class'][key] = {}
                for tag, score in value.items():
                    
                    scores['per_class'][key][tag] = float(score)

        logger.info("########## TOKEN LEVEL scores ###############")
        
        logger.info(class_report)
        # uncomment for score with negative class included
        #logger.info("########## Multi-class scores ###############")
        #logger.info("acc: {}, rec: {}, precision: {}, f1 : {}, f1_macro : {}".format(scores['acc'], scores['recall'], scores['precision'], scores['f1'], scores['f1_macro']))
        
        logger.info("######## Multi-class scores w/o neg class (O) #######")
        logger.info("acc: {}, rec_micro: {}, precision_micro: {}, f1_micro : {}, rec_macro: {}, precision_macro: {}, f1_macro : {}".format(scores['overall']['acc'], scores['overall']['recall_micro'], scores['overall']['precision_micro'], scores['overall']['f1_micro'], scores['overall']['recall_macro'], scores['overall']['precision_macro'], scores['overall']['f1_macro']))
        #logger.info(classification_report(label_types, prediction_types, zero_division=1))
        #scores['report_results'] = classification_report(label_types, prediction_types, output_dict = True, zero_division=1)

        return scores


    def _convert_to_iob(self, labels_no_sub, predictions_no_sub, entity_labels, recognition=False):
        labels_iob = []
        predictions_iob = []


        for i in range(len(labels_no_sub)):
            labels_sent = []
            pred_sent = []
            for j in range(len(labels_no_sub[i])):
                curr_lab = labels_no_sub[i][j] - (1 if 'multiclass' not in self.args.mode else 0)
                lab = entity_labels[curr_lab] if not recognition else 'ENT'
                if labels_no_sub[i][j] != 0:
                    if j-1 < 0 or labels_no_sub[i][j -1] != labels_no_sub[i][j]:
                        labels_sent.append('B-' + lab)
                    else:# j+1 < len(labels_no_sub) and labels_no_sub[i][j +1] !=0:
                        labels_sent.append('I-' + lab)
                else:
                    labels_sent.append('O')

            for j in range(len(predictions_no_sub[i])):
                curr_lab = predictions_no_sub[i][j] - (1 if 'multiclass' not in self.args.mode else 0)
                lab = entity_labels[curr_lab] if not recognition else 'ENT'
                # if recognition:
                #     lab = 'ENT' if labels_no_sub[i][j] >= 1 else 'NEG'
                if predictions_no_sub[i][j] != 0:
                    if j-1 < 0 or predictions_no_sub[i][j -1] != predictions_no_sub[i][j]:
                        pred_sent.append('B-' + lab)
                    else:# j+1 < len(labels_no_sub) and labels_no_sub[i][j +1] !=0:
                        pred_sent.append('I-' + lab)
                else:
                    pred_sent.append('O')
            labels_iob.append(labels_sent)
            predictions_iob.append(pred_sent)

            # print(labels_iob)

        return labels_iob, predictions_iob


    #Convert binary predictions to entity type
    def convert_binary_to_types_tagger(self, label, predictions, entity_labels, description_types, text = None):
        predictions_types = []
        label_types = []
        for i, pred in enumerate(predictions):
            label_list = []
            for j, l in enumerate(pred):
                if l == 1:
                    label_list.append(entity_labels.index(description_types[i]) + 1)
                else:
                    label_list.append(0)
            predictions_types.append(label_list)
        for i, lab in enumerate(label):
            label_list = []
            for j, l in enumerate(lab):
                if l == 1:
                    # print(entity_labels)
                    # print(description_types[i])
                    label_list.append(entity_labels.index(description_types[i])+ 1)
                else:
                    label_list.append(0)
            label_types.append(label_list)
        return label_types, predictions_types

    #Convert the token-based labels to chunks
    def _convert_to_chunks(self, labels_no_sub, predictions_no_sub):
        labels_chunk = []
        predictions_chunk = []

        for i in range(len(labels_no_sub)):

            in_chunk = False
            pred_chunk = True
            lab = []
            pred = []
            curr_lab = -1
            for j in range(len(labels_no_sub[i]) -1):
                if curr_lab != -1 and labels_no_sub[i][j +1] != curr_lab and in_chunk:
                    lab.append(curr_lab)
                    # lab.append(labels_no_sub[i][j])
                    pred.append(curr_lab if pred_chunk else 0)
                    pred.append(predictions_no_sub[i][j])
                    in_chunk = False
                    curr_lab = -1
                    pred_chunk = True
                elif labels_no_sub[i][j] > 0:
                    in_chunk = True
                    curr_lab = labels_no_sub[i][j]
                    pred_chunk = True if predictions_no_sub[i][j] == curr_lab and pred_chunk != False else False
                    continue
                else:
                    if (len(pred) > 0 and predictions_no_sub[i][j] == pred[-1]) or  predictions_no_sub[i][j] == 0:
                        continue
                    else:
                        lab.append(labels_no_sub[i][j])
                        pred.append(predictions_no_sub[i][j])
            labels_chunk.append(lab)
            predictions_chunk.append(pred)
        return labels_chunk, predictions_chunk


"""Addition proposed for openbioner.utils.evaluation; no inference is run here.

BIO is constructed on a shared span-boundary grid for SCORING ONLY. This is
an exact-span consistency check with seqeval, not the paper's word-token score.
"""


def reference_token_alignment(text, gold_spans, predicted_spans):
    """Fixed HUMAID reference tokens; predictions never define scoring units.

    Like read_data_humaid(), use whitespace-word boundaries plus GOLD entity
    boundaries. Project each fixed predicted span onto a token's first raw
    character. This is a word/reference-token metric, not a character-overlap
    metric or a tokenizer-specific BPE metric. Prediction spans stay unchanged.
    """
    import re

    boundaries = {0, len(text)}

    for match in re.finditer(r"\S+", text):
        boundaries.update((match.start(), match.end()))

    for start, end, _ in gold_spans:
        if not text[start:end].strip():
            raise ValueError(
                "A gold entity contains only whitespace; cannot score reference tokens."
            )
        boundaries.update((start, end))

    boundaries = sorted(boundaries)
    tokens = []
    gold_cursor, predicted_cursor = 0, 0
    previous_gold, previous_prediction = None, None
    projected_predictions = set()

    for start, end in zip(boundaries, boundaries[1:]):
        if start == end or text[start:end].isspace():
            continue

        while (
            gold_cursor < len(gold_spans)
            and gold_spans[gold_cursor][1] <= start
        ):
            gold_cursor += 1

        while (
            predicted_cursor < len(predicted_spans)
            and predicted_spans[predicted_cursor][1] <= start
        ):
            predicted_cursor += 1

        gi = (
            gold_cursor
            if (
                gold_cursor < len(gold_spans)
                and gold_spans[gold_cursor][0] <= start < gold_spans[gold_cursor][1]
            )
            else None
        )

        pi = (
            predicted_cursor
            if (
                predicted_cursor < len(predicted_spans)
                and predicted_spans[predicted_cursor][0]
                <= start
                < predicted_spans[predicted_cursor][1]
            )
            else None
        )

        gold_type = gold_spans[gi][2] if gi is not None else "NEG"
        predicted_type = predicted_spans[pi][2] if pi is not None else "NEG"

        if gi is not None and end > gold_spans[gi][1]:
            raise ValueError("Reference token crosses a gold boundary.")

        gold_bio = (
            ("I-" if gi == previous_gold else "B-") + gold_type
            if gi is not None
            else "O"
        )

        predicted_bio = (
            ("I-" if pi == previous_prediction else "B-") + predicted_type
            if pi is not None
            else "O"
        )

        if pi is not None:
            projected_predictions.add(pi)

        tokens.append(
            {
                "start_char": start,
                "end_char": end,
                "text": text[start:end],
                "gold_type": gold_type,
                "predicted_type": predicted_type,
                "gold_bio": gold_bio,
                "predicted_bio": predicted_bio,
            }
        )

        previous_gold, previous_prediction = gi, pi

    return tokens, len(predicted_spans) - len(projected_predictions)


def evaluate_span_records(records, entity_types):
    """Score saved predictions without using annotations as model inputs.

    The shared BIO grid checks exact-span consistency. Token-level type F1
    uses separate fixed HUMAID reference tokens.
    """
    import math
    import re
    from numbers import Integral, Real

    from seqeval.metrics import classification_report
    from seqeval.scheme import IOB2

    def native_numbers(value):
        if isinstance(value, dict):
            return {
                key: native_numbers(item)
                for key, item in value.items()
            }
        if isinstance(value, (tuple, list)):
            return [native_numbers(item) for item in value]
        if isinstance(value, Integral):
            return int(value)
        if isinstance(value, Real):
            return float(value)
        return value

    entity_types = list(entity_types)

    if (
        not entity_types
        or len(set(entity_types)) != len(entity_types)
        or any(
            not isinstance(label, str) or not label or label == "NEG"
            for label in entity_types
        )
    ):
        raise ValueError(
            "Provide unique, nonempty entity type names, excluding NEG."
        )

    allowed = set(entity_types)

    def canonical_spans(text, entities):
        spans = set()

        for entity in entities:
            start = entity["start_char"]
            end = entity["end_char"]
            label = entity["entity_type"]

            if (
                isinstance(start, bool)
                or isinstance(end, bool)
                or not isinstance(start, int)
                or not isinstance(end, int)
                or not 0 <= start < end <= len(text)
                or label not in allowed
            ):
                raise ValueError(
                    "Invalid entity offset or type in saved predictions."
                )

            if "text" in entity and entity["text"] != text[start:end]:
                raise ValueError(
                    "Entity text does not match its saved character offsets."
                )

            spans.add((start, end, label))

        ordered = sorted(spans)

        if any(
            left[1] > right[0]
            for left, right in zip(ordered, ordered[1:])
        ):
            raise ValueError(
                "Overlapping entities are not representable by flat BIO."
            )

        return ordered

    def to_bio(segments, spans):
        tags, cursor = [], 0

        for start, end in segments:
            while cursor < len(spans) and spans[cursor][1] <= start:
                cursor += 1

            if (
                cursor < len(spans)
                and spans[cursor][0] <= start < spans[cursor][1]
            ):
                left, right, label = spans[cursor]

                if end > right:
                    raise ValueError(
                        "A scoring segment crosses an entity boundary."
                    )

                tags.append(("B-" if start == left else "I-") + label)
            else:
                tags.append("O")

        return tags

    def scores(tp, fp, fn):
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": (
                2 * tp / (2 * tp + fp + fn)
                if 2 * tp + fp + fn
                else 0.0
            ),
        }

    totals = [0, 0, 0]
    per_type = {label: [0, 0, 0] for label in entity_types}

    token_totals = [0, 0, 0]
    token_per_type = {label: [0, 0, 0] for label in entity_types}
    reference_token_count, unprojected_span_count = 0, 0

    gold_sequences, predicted_sequences, per_record = [], [], []
    identifiers = set()

    for record in records:
        record_id = record["record_id"]
        text = record["text"]

        if record_id in identifiers:
            raise ValueError("Duplicate record IDs in saved predictions.")

        identifiers.add(record_id)

        gold = canonical_spans(text, record["gold_entities"])
        predicted = canonical_spans(text, record["predicted_entities"])

        word_tokens, unprojected = reference_token_alignment(
            text, gold, predicted
        )

        reference_token_count += len(word_tokens)
        unprojected_span_count += unprojected
        token_count = [0, 0, 0]

        for token in word_tokens:
            g_type = token["gold_type"]
            p_type = token["predicted_type"]

            if g_type == p_type and g_type != "NEG":
                token_count[0] += 1
                token_per_type[g_type][0] += 1

            elif g_type != p_type:
                if p_type != "NEG":
                    token_count[1] += 1
                    token_per_type[p_type][1] += 1

                if g_type != "NEG":
                    token_count[2] += 1
                    token_per_type[g_type][2] += 1

        token_totals = [
            left + right
            for left, right in zip(token_totals, token_count)
        ]

        boundaries = {0, len(text)}

        for match in re.finditer(r"\S+", text):
            boundaries.update((match.start(), match.end()))

        for start, end, _ in gold + predicted:
            boundaries.update((start, end))

        boundaries = sorted(boundaries)
        segments = list(zip(boundaries, boundaries[1:]))

        gold_bio = to_bio(segments, gold)
        predicted_bio = to_bio(segments, predicted)

        gold_sequences.append(gold_bio)
        predicted_sequences.append(predicted_bio)

        g, p = set(gold), set(predicted)
        count = [len(g & p), len(p - g), len(g - p)]

        totals = [
            left + right
            for left, right in zip(totals, count)
        ]

        for label in entity_types:
            gl = {span for span in g if span[2] == label}
            pl = {span for span in p if span[2] == label}

            values = [
                len(gl & pl),
                len(pl - gl),
                len(gl - pl),
            ]

            per_type[label] = [
                left + right
                for left, right in zip(per_type[label], values)
            ]

        per_record.append(
            {
                "record_id": record_id,
                "segments": [list(pair) for pair in segments],
                "gold_bio": gold_bio,
                "predicted_bio": predicted_bio,
                "strict_span": scores(*count),
                "both_empty": not g and not p,
                "token_level": scores(*token_count),
                "reference_tokens": word_tokens,
                "predicted_spans_without_token_anchor": unprojected,
            }
        )

    if not identifiers:
        raise ValueError("No saved prediction records were provided.")

    micro = scores(*totals)
    typed = {
        label: scores(*count)
        for label, count in per_type.items()
    }
    token_typed = {
        label: scores(*count)
        for label, count in token_per_type.items()
    }

    has_entities = any(
        sum(count) for count in per_type.values()
    )

    if has_entities:
        seqeval_report = native_numbers(
            classification_report(
                gold_sequences,
                predicted_sequences,
                mode="strict",
                scheme=IOB2,
                output_dict=True,
                zero_division=0,
            )
        )
        seqeval_micro = seqeval_report["micro avg"]
    else:
        seqeval_report = {}
        seqeval_micro = {
            "precision": 0.0,
            "recall": 0.0,
            "f1-score": 0.0,
            "support": 0,
        }

    for name, key in [
        ("precision", "precision"),
        ("recall", "recall"),
        ("f1", "f1-score"),
    ]:
        if not math.isclose(
            micro[name],
            seqeval_micro[key],
            abs_tol=1e-12,
            rel_tol=1e-12,
        ):
            raise ValueError(
                "BIO seqeval and exact-span counts disagree; "
                "inspect scoring alignment."
            )

    metrics = {
        "rows": len(identifiers),
        "primary_metric": "strict_span.micro.f1",
        "strict_span": {
            "micro": micro,
            "per_type": typed,
            "macro_f1_all_schema_types": (
                sum(item["f1"] for item in typed.values())
                / len(typed)
            ),
        },
        "token_level": {
            "micro": scores(*token_totals),
            "per_type": token_typed,
            "macro_f1_all_schema_types": (
                sum(item["f1"] for item in token_typed.values())
                / len(token_typed)
            ),
            "reference_token_count": reference_token_count,
            "reference_units": (
                "HUMAID reader policy: whitespace-word boundaries plus "
                "original gold boundaries; no predicted boundaries"
            ),
            "prediction_projection": (
                "type at the first raw character of each reference token"
            ),
            "bio_prefixes_ignored_for_type_f1": True,
            "negative_class_excluded_from_f1": True,
            "predicted_spans_without_token_anchor": unprojected_span_count,
        },
        "bio_seqeval": {
            "unit": "shared span-boundary segments, including whitespace",
            "scheme": "IOB2",
            "mode": "strict",
            "micro": seqeval_micro,
            "classification_report": seqeval_report,
        },
        "span_bio_agreement": True,
        "protocol_note": (
            "Exact-span BIO consistency check; not the original paper's "
            "word-token seqeval protocol."
        ),
        "prediction_boundary_policy": (
            "No rounding, dropping, or relabeling of saved predicted spans."
        ),
        "same_type_adjacent_gold_mentions": (
            "Preserved as distinct B starts from original spans."
        ),
        "model_inference_executed": False,
    }

    return metrics, per_record
