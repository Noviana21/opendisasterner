"""Validation/test inference with text-only windows and strict character-span F1.

No gold boundary is used to tokenize, window, select candidates, or predict.
This is an initial decoder for the type-only architecture, not a boundary head.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path


NEG_DESCRIPTION = ("A token or text span that does not belong "
                   "to any of the defined entity types.")


def canonical(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.casefold())
                   if not c.isspace() and unicodedata.category(c) != "Mn")


def aligned_piece_offsets(word, start, pieces, tokenizer):
    """Exact when decoded pieces match raw text modulo case/accents/whitespace.

    Normalized URLs, mentions, emoji descriptions, and unknown tokens fall back
    to a whole-word prediction. No gold annotations enter this function.
    """
    fragments = []
    if hasattr(tokenizer, "normalizeTweet"):
        fragments = [piece[:-2] if piece.endswith("@@") else piece for piece in pieces]
    elif hasattr(tokenizer, "wordpiece_tokenizer"):
        fragments = [piece[2:] if piece.startswith("##") else piece for piece in pieces]
    else:
        previous = ""
        for i in range(len(pieces)):
            current = tokenizer.convert_tokens_to_string(pieces[:i + 1])
            if not current.startswith(previous) or "\ufffd" in current:
                return None
            fragments.append(current[len(previous):])
            previous = current
    normalized_word, origins = "", []
    for i, character in enumerate(word):
        normalized_part = canonical(character)
        normalized_word += normalized_part
        origins.extend([i] * len(normalized_part))
    cleaned = [canonical(piece) for piece in fragments]
    if "".join(cleaned) != normalized_word or not normalized_word:
        return None
    offsets, cursor = [], 0
    for fragment in cleaned:
        if not fragment:
            offsets.append(None)
            continue
        stop = cursor + len(fragment)
        if cursor and origins[cursor - 1] == origins[cursor]:
            return None
        if stop < len(origins) and origins[stop - 1] == origins[stop]:
            return None
        left, right = origins[cursor], origins[stop - 1] + 1
        while right < len(word) and unicodedata.category(word[right]) == "Mn":
            right += 1
        offsets.append((start + left, start + right))
        cursor = stop
    return offsets


def text_features(text, tokenizer):
    tokens, words = [], []
    for match in re.finditer(r"\S+", text):
        pieces = tokenizer.tokenize(match.group())
        offsets = aligned_piece_offsets(match.group(), match.start(), pieces, tokenizer)
        words.append({"start": match.start(), "end": match.end(),
                      "token_start": len(tokens), "token_end": len(tokens) + len(pieces),
                      "offsets": offsets})
        tokens.extend(pieces)
    return tokens, words


def token_windows(length, budget, overlap):
    if budget <= 0 or not 0 <= overlap < budget:
        raise ValueError("Invalid text budget/window overlap.")
    start = 0
    while start < length:
        end = min(start + budget, length)
        yield start, end
        if end == length:
            break
        start = end - overlap


def decode(text, words, probabilities, labels):
    units, fallback_words = [], 0
    for word in words:
        first, end = word["token_start"], word["token_end"]
        if first == end:
            fallback_words += 1
            units.append((word["start"], word["end"], "NEG"))
            continue
        offsets = word["offsets"]
        if offsets is None:
            fallback_words += 1
            vector = [sum(probabilities[i][c] for i in range(first, end)) / (end - first)
                      for c in range(len(labels))]
            units.append((word["start"], word["end"], labels[max(range(len(vector)), key=vector.__getitem__)]))
        else:
            for i, offset in enumerate(offsets, start=first):
                if offset is not None:
                    vector = probabilities[i]
                    units.append((*offset, labels[max(range(len(vector)), key=vector.__getitem__)]))
    entities, current = [], None
    for start, end, label in units:
        if label == "NEG":
            if current is not None:
                entities.append(current)
                current = None
        elif current is not None and current["entity_type"] == label and start >= current["end_char"]:
            current["end_char"] = end
        else:
            if current is not None:
                entities.append(current)
            current = {"start_char": start, "end_char": end, "entity_type": label}
    if current is not None:
        entities.append(current)
    for entity in entities:
        entity["text"] = text[entity["start_char"]:entity["end_char"]]
    return entities, fallback_words


def entity_set(entities):
    return {(int(e["start_char"]), int(e["end_char"]), e["entity_type"]) for e in entities}


def counts_to_scores(tp, fp, fn):
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--description-file", type=Path)
    parser.add_argument("--overlap", type=int, default=-1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--save-probabilities", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.output_dir.exists():
        raise FileExistsError("Choose a new output directory; previous evaluations are preserved.")
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from openbioner.models.transformers_ner import BertTaggerMultiClass
    from openbioner.dataloaders.dataloader import build_pair_inputs

    config = AutoConfig.from_pretrained(str(args.checkpoint), local_files_only=True)
    if not isinstance(getattr(config, "finetuning_task", None), dict):
        raise ValueError("This is not a trained cross-encoder NER checkpoint. A DAPT/MLM checkpoint alone cannot provide NER F1.")
    experiment_path = args.checkpoint / "experiment_config.json"
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    labels = experiment["entity_labels"]
    if not labels or labels[0] != "NEG":
        raise ValueError("Checkpoint label order must start with NEG.")
    if args.description_file:
        descriptions = json.loads(args.description_file.read_text(encoding="utf-8-sig"))
        descriptions["NEG"] = NEG_DESCRIPTION
    else:
        descriptions = experiment["descriptions"]["refine"]
    if set(descriptions) != set(labels):
        raise ValueError("This evaluator requires the checkpoint's HUMAID label schema.")
    tokenizer = AutoTokenizer.from_pretrained(str(args.checkpoint), local_files_only=True,
                                             normalization=True)
    bpe = args.checkpoint / "bpe.codes"
    if bpe.is_file() and hasattr(tokenizer, "bpe_ranks"):
        pairs = []
        for line in bpe.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue
            if len(parts) not in (2, 3):
                raise ValueError("Invalid BERTweet BPE file.")
            pairs.append(tuple(parts[:2]))
        tokenizer.bpe_ranks = {pair: rank for rank, pair in enumerate(pairs)}
        tokenizer.cache.clear()
    maximum = int(experiment["arguments"]["max_sequence_length"])
    description_cap = int(experiment["arguments"]["max_description_length"])
    description_tokens = [
        tokenizer.tokenize(descriptions[label])
        for label in labels
    ]
    truncated = [
        label
        for label, pieces in zip(labels, description_tokens)
        if len(pieces) > description_cap
    ]
    if truncated:
        lengths = {
            label: len(pieces)
            for label, pieces in zip(labels, description_tokens)
            if len(pieces) > description_cap
        }
        raise ValueError(
            f"Deskripsi inference melebihi cap checkpoint="
            f"{description_cap}: {lengths}. "
            "Deskripsi tidak dipotong. "
            "Samakan kebijakan panjang training dan inference."
        )
    hypotheses = [
        tokenizer.convert_tokens_to_ids(pieces)
        for pieces in description_tokens
    ]
    budget = (
        maximum
        - max(map(len, hypotheses))
        - tokenizer.num_special_tokens_to_add(pair=True)
    )
    overlap = budget // 2 if args.overlap == -1 else args.overlap
    list(token_windows(1, budget, overlap))  # Validate window settings before loading weights.
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer has no padding ID.")
    device = torch.device(args.device)
    encoder = AutoModel.from_config(config)
    model = BertTaggerMultiClass(encoder=encoder, config=config)
    state = torch.load(args.checkpoint / "pytorch_model.bin", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model.requires_grad_(False)
    model.eval().to(device)
    input_file = args.data_dir / f"{args.split}.parquet"
    rows = pq.read_table(input_file).to_pylist()
    if any(row.get("is_augmented", False) for row in rows):
        raise ValueError("Validation/test must contain original held-out records only.")
    if args.limit is not None:
        rows = rows[:args.limit]
    if len({row["record_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate record IDs in evaluation.")
    args.output_dir.mkdir(parents=True)
    totals = [0, 0, 0]
    per_type = {label: [0, 0, 0] for label in labels if label != "NEG"}
    fallback_total = 0
    started = time.perf_counter()
    with (args.output_dir / "predictions.jsonl").open("w", encoding="utf-8") as output:
        for number, row in enumerate(rows, 1):
            text = row["text"]
            tokens, words = text_features(text, tokenizer)
            sums = [[0.0] * len(labels) for _ in tokens]
            visits = [0] * len(tokens)
            for start, end in token_windows(len(tokens), budget, overlap):
                premise = tokenizer.convert_tokens_to_ids(tokens[start:end])
                pairs = [build_pair_inputs(tokenizer, premise, hypothesis) for hypothesis in hypotheses]
                width = max(len(ids) for ids, _ in pairs)
                ids = torch.tensor([[pair[0] + [tokenizer.pad_token_id] * (width - len(pair[0]))]
                                    for pair in pairs], dtype=torch.long, device=device)
                masks = torch.tensor([[[1] * len(pair[0]) + [0] * (width - len(pair[0]))]
                                      for pair in pairs], dtype=torch.long, device=device)
                segments = torch.tensor([[pair[1] + [0] * (width - len(pair[1]))]
                                         for pair in pairs], dtype=torch.long, device=device)
                sep = 1 + len(premise)
                with torch.inference_mode():
                    logits, _ = model(input_ids=ids, attention_mask=masks, token_type_ids=segments,
                                      sep_index=torch.tensor([sep], device=device),
                                      seq_mask=torch.ones((1, sep), dtype=torch.uint8, device=device),
                                      split=torch.tensor(1, device=device), labels=None)
                    probabilities = logits[0, 1:sep].softmax(dim=-1).cpu().tolist()
                for offset, vector in enumerate(probabilities, start=start):
                    visits[offset] += 1
                    sums[offset] = [a + b for a, b in zip(sums[offset], vector)]
            if any(count == 0 for count in visits):
                raise ValueError("A text subtoken was not covered by any inference window.")
            averaged = [[value / visits[i] for value in vector] for i, vector in enumerate(sums)]
            predicted, fallback = decode(text, words, averaged, labels)
            fallback_total += fallback
            # Gold is first used here, after prediction has finished.
            gold = entity_set(row["entities"])
            prediction = entity_set(predicted)
            if any(label not in per_type for _, _, label in gold):
                raise ValueError("Unknown gold entity type.")
            tp, fp, fn = len(gold & prediction), len(prediction - gold), len(gold - prediction)
            totals = [totals[0] + tp, totals[1] + fp, totals[2] + fn]
            for label in per_type:
                g = {entity for entity in gold if entity[2] == label}
                p = {entity for entity in prediction if entity[2] == label}
                values = per_type[label]
                values[0] += len(g & p)
                values[1] += len(p - g)
                values[2] += len(g - p)
            record = {"record_id": row["record_id"], "text": text,
                      "gold_entities": row["entities"], "predicted_entities": predicted,
                      "scores": counts_to_scores(tp, fp, fn),
                      "both_empty": not gold and not prediction,
                      "paired_tweet_f1": 1.0 if not gold and not prediction else counts_to_scores(tp, fp, fn)["f1"],
                      "fallback_words": fallback}
            if args.save_probabilities:
                record.update(subtokens=tokens, probabilities=averaged, probability_labels=labels)
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            if number % 100 == 0:
                print(f"Evaluated {number}/{len(rows)}", flush=True)
    metrics = {"split": args.split, "rows": len(rows), "preliminary_subset": args.limit is not None,
               "checkpoint": str(args.checkpoint), "micro": counts_to_scores(*totals),
               "per_type": {label: counts_to_scores(*values) for label, values in per_type.items()},
               "gold_matching": "exact (start_char,end_char,entity_type); no gold used as model input",
               "decoder": "subtoken type runs; normalized/unknown words use whole-word mean probabilities",
               "known_limit": "Adjacent distinct mentions of the same type can merge in this type-only model.",
               "fallback_words": fallback_total, "truncated_descriptions": truncated,
               "text_token_budget": budget, "overlap": overlap, "device": args.device,
               "elapsed_seconds": time.perf_counter() - started,
               "data_sha256": hashlib.sha256(input_file.read_bytes()).hexdigest()}
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
