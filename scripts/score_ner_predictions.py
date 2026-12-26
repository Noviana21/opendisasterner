"""Rescore saved NER predictions via openbioner.utils.evaluation; CPU only.

This command does not load a language model or rerun inference.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--label-definitions", type=Path, default=Path("data/label_definitions.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Use a new scoring output directory.")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from openbioner.utils.evaluation import evaluate_span_records
    definitions = json.loads(args.label_definitions.read_text(encoding="utf-8-sig"))
    entity_types = [item["code"] for item in definitions["entity_types"]]

    def records():
        with args.predictions.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    yield json.loads(line)

    metrics, bio_records = evaluate_span_records(records(), entity_types)
    source_metrics_path = args.predictions.parent / "metrics.json"
    if source_metrics_path.is_file():
        source_metrics = json.loads(source_metrics_path.read_text(encoding="utf-8-sig"))
        metrics["inference_context"] = {key: source_metrics[key] for key in
            ["checkpoint", "split", "preliminary_subset", "data_sha256", "decoder", "known_limit"]
            if key in source_metrics}
        if source_metrics.get("rows", metrics["rows"]) != metrics["rows"]:
            raise ValueError("Saved metrics and prediction row counts differ.")
        for name, value in source_metrics.get("micro", {}).items():
            if name in metrics["strict_span"]["micro"] and not math.isclose(
                    value, metrics["strict_span"]["micro"][name], abs_tol=1e-12, rel_tol=1e-12):
                raise ValueError("Saved strict-span metrics differ from the predictions being rescored.")
    metrics["predictions_sha256"] = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    with (args.output_dir / "bio_alignment.jsonl").open("w", encoding="utf-8") as destination:
        for record in bio_records:
            destination.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
