"""Addition proposed for openbioner.utils.evaluation; no inference is run here.

BIO is constructed on a shared span-boundary grid for SCORING ONLY. This is
an exact-span consistency check with seqeval, not the paper's word-token score.
"""


def evaluate_span_records(records, entity_types):
    """Score saved predictions without using annotations as model inputs.

    Every raw text character belongs to one grid segment. The grid includes
    whitespace-word boundaries and all gold/predicted span boundaries, keeping
    partial-word and adjacent same-type mentions distinguishable. No boundary
    is rounded and no unaligned prediction is dropped. Predictions are already
    fixed before this scoring grid is constructed.
    """
    import math
    import re
    from numbers import Integral, Real
    from seqeval.metrics import classification_report
    from seqeval.scheme import IOB2

    def native_numbers(value):
        if isinstance(value, dict):
            return {key: native_numbers(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [native_numbers(item) for item in value]
        if isinstance(value, Integral):
            return int(value)
        if isinstance(value, Real):
            return float(value)
        return value

    entity_types = list(entity_types)
    if (not entity_types or len(set(entity_types)) != len(entity_types)
            or any(not isinstance(label, str) or not label or label == "NEG"
                   for label in entity_types)):
        raise ValueError("Provide unique, nonempty entity type names, excluding NEG.")
    allowed = set(entity_types)

    def canonical_spans(text, entities):
        spans = set()
        for entity in entities:
            start, end, label = (entity["start_char"], entity["end_char"], entity["entity_type"])
            if (isinstance(start, bool) or isinstance(end, bool)
                    or not isinstance(start, int) or not isinstance(end, int)
                    or not 0 <= start < end <= len(text) or label not in allowed):
                raise ValueError("Invalid entity offset or type in saved predictions.")
            if "text" in entity and entity["text"] != text[start:end]:
                raise ValueError("Entity text does not match its saved character offsets.")
            spans.add((start, end, label))
        ordered = sorted(spans)
        if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
            raise ValueError("Overlapping entities are not representable by flat BIO.")
        return ordered

    def to_bio(segments, spans):
        tags, cursor = [], 0
        for start, end in segments:
            while cursor < len(spans) and spans[cursor][1] <= start:
                cursor += 1
            if cursor < len(spans) and spans[cursor][0] <= start < spans[cursor][1]:
                left, right, label = spans[cursor]
                if end > right:
                    raise ValueError("A scoring segment crosses an entity boundary.")
                tags.append(("B-" if start == left else "I-") + label)
            else:
                tags.append("O")
        return tags

    def scores(tp, fp, fn):
        return {"tp": tp, "fp": fp, "fn": fn,
                "precision": tp / (tp + fp) if tp + fp else 0.0,
                "recall": tp / (tp + fn) if tp + fn else 0.0,
                "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}

    totals = [0, 0, 0]
    per_type = {label: [0, 0, 0] for label in entity_types}
    gold_sequences, predicted_sequences, per_record = [], [], []
    identifiers = set()
    for record in records:
        record_id, text = record["record_id"], record["text"]
        if record_id in identifiers:
            raise ValueError("Duplicate record IDs in saved predictions.")
        identifiers.add(record_id)
        gold = canonical_spans(text, record["gold_entities"])
        predicted = canonical_spans(text, record["predicted_entities"])
        boundaries = {0, len(text)}
        for match in re.finditer(r"\S+", text):
            boundaries.update((match.start(), match.end()))
        for start, end, _ in gold + predicted:
            boundaries.update((start, end))
        boundaries = sorted(boundaries)
        segments = list(zip(boundaries, boundaries[1:]))
        gold_bio, predicted_bio = to_bio(segments, gold), to_bio(segments, predicted)
        gold_sequences.append(gold_bio)
        predicted_sequences.append(predicted_bio)
        g, p = set(gold), set(predicted)
        count = [len(g & p), len(p - g), len(g - p)]
        totals = [left + right for left, right in zip(totals, count)]
        for label in entity_types:
            gl = {span for span in g if span[2] == label}
            pl = {span for span in p if span[2] == label}
            values = [len(gl & pl), len(pl - gl), len(gl - pl)]
            per_type[label] = [left + right for left, right in zip(per_type[label], values)]
        per_record.append({"record_id": record_id, "segments": [list(pair) for pair in segments],
                           "gold_bio": gold_bio, "predicted_bio": predicted_bio,
                           "strict_span": scores(*count), "both_empty": not g and not p})

    if not identifiers:
        raise ValueError("No saved prediction records were provided.")
    micro = scores(*totals)
    typed = {label: scores(*count) for label, count in per_type.items()}
    has_entities = any(sum(count) for count in per_type.values())
    if has_entities:
        seqeval_report = native_numbers(classification_report(gold_sequences, predicted_sequences,
                            mode="strict", scheme=IOB2, output_dict=True, zero_division=0))
        seqeval_micro = seqeval_report["micro avg"]
    else:
        seqeval_report = {}
        seqeval_micro = {"precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 0}
    for name, key in [("precision", "precision"), ("recall", "recall"), ("f1", "f1-score")]:
        if not math.isclose(micro[name], seqeval_micro[key], abs_tol=1e-12, rel_tol=1e-12):
            raise ValueError("BIO seqeval and exact-span counts disagree; inspect scoring alignment.")
    metrics = {
        "rows": len(identifiers), "primary_metric": "strict_span.micro.f1",
        "strict_span": {"micro": micro, "per_type": typed,
                        "macro_f1_all_schema_types": sum(item["f1"] for item in typed.values()) / len(typed)},
        "bio_seqeval": {"unit": "shared span-boundary segments, including whitespace",
                        "scheme": "IOB2", "mode": "strict", "micro": seqeval_micro,
                        "classification_report": seqeval_report},
        "span_bio_agreement": True,
        "protocol_note": "Exact-span BIO consistency check; not the original paper's word-token seqeval protocol.",
        "prediction_boundary_policy": "No rounding, dropping, or relabeling of saved predicted spans.",
        "same_type_adjacent_gold_mentions": "Preserved as distinct B starts from original spans.",
        "model_inference_executed": False,
    }
    return metrics, per_record
