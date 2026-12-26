"""Synthetic scoring checks; no model, GPU, or training dependency."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("draft_span_evaluation", ROOT / "openbioner/utils/evaluation.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)
LABELS = ["PERSON", "LOCATION"]


def span(start, end, label="PERSON"):
    return {"start_char": start, "end_char": end, "entity_type": label}


def record(text, gold=(), predicted=(), record_id="example"):
    return {"record_id": record_id, "text": text, "gold_entities": list(gold),
            "predicted_entities": list(predicted)}


class SpanEvaluationTests(unittest.TestCase):
    def test_exact_span_and_seqeval_agree(self):
        rows = [record("Ali", [span(0, 3)], [span(0, 3)], "true_positive"),
                record("Budi", [span(0, 4)], [], "false_negative"),
                record("Jakarta", [], [span(0, 7, "LOCATION")], "false_positive")]
        result, _ = module.evaluate_span_records(rows, LABELS)
        self.assertEqual(result["strict_span"]["micro"],
            {"tp": 1, "fp": 1, "fn": 1, "precision": .5, "recall": .5, "f1": .5})
        self.assertEqual(result["bio_seqeval"]["micro"]["f1-score"], .5)
        json.dumps(result, allow_nan=False)

    def test_adjacent_same_type_gold_boundaries_are_preserved(self):
        result, aligned = module.evaluate_span_records([
            record("AliBudi", [span(0, 3), span(3, 7)], [span(0, 7)])], LABELS)
        self.assertEqual(aligned[0]["gold_bio"], ["B-PERSON", "B-PERSON"])
        self.assertEqual(aligned[0]["predicted_bio"], ["B-PERSON", "I-PERSON"])
        self.assertEqual([result["strict_span"]["micro"][name] for name in ["tp", "fp", "fn"]], [0, 1, 2])

    def test_hashtags_partial_words_and_whitespace_are_not_rounded(self):
        for row in [record("#Jakarta", [span(1, 8, "LOCATION")], [span(0, 8, "LOCATION")]),
                    record("Jakarta", [span(0, 7, "LOCATION")], [span(1, 7, "LOCATION")]),
                    record(" Ali", [span(1, 4)], [span(0, 4)])]:
            with self.subTest(text=row["text"]):
                result, _ = module.evaluate_span_records([row], LABELS)
                self.assertEqual(result["strict_span"]["micro"]["f1"], 0)

    def test_gold_changes_do_not_modify_saved_predictions(self):
        row = record("Ali Jakarta", [span(0, 3)], [span(4, 11, "LOCATION")])
        unchanged = copy.deepcopy(row)
        module.evaluate_span_records([row], LABELS)
        self.assertEqual(row, unchanged)
        row["gold_entities"] = [span(4, 11, "LOCATION")]
        module.evaluate_span_records([row], LABELS)
        self.assertEqual(row["predicted_entities"], unchanged["predicted_entities"])

    def test_empty_gold_rows_and_empty_text_are_kept(self):
        rows = [record("Ali", [], [span(0, 3)], "false_positive"), record("", [], [], "empty")]
        result, aligned = module.evaluate_span_records(rows, LABELS)
        self.assertEqual(result["rows"], 2)
        self.assertEqual(result["strict_span"]["micro"]["fp"], 1)
        self.assertTrue(aligned[1]["both_empty"])
        result, _ = module.evaluate_span_records([rows[1]], LABELS)
        self.assertEqual(result["strict_span"]["micro"]["f1"], 0)

    def test_invalid_and_overlapping_spans_fail(self):
        for entities in [[span(-1, 2)], [span(0, 4)], [span(0, 1, "UNKNOWN")],
                         [span(0, 2), span(1, 3)]]:
            with self.subTest(entities=entities), self.assertRaises(ValueError):
                module.evaluate_span_records([record("Ali", entities, [])], LABELS)

    def test_duplicate_record_ids_fail_and_duplicate_spans_are_deduplicated(self):
        row = record("Ali", [span(0, 3)], [span(0, 3), span(0, 3)])
        result, _ = module.evaluate_span_records([row], LABELS)
        self.assertEqual(result["strict_span"]["micro"]["tp"], 1)
        with self.assertRaises(ValueError):
            module.evaluate_span_records([row, row], LABELS)

    def test_legacy_converter_starts_new_bio_entity_on_type_change(self):
        from types import SimpleNamespace
        instance = module.evaluator_tagger.__new__(module.evaluator_tagger)
        instance.args = SimpleNamespace(mode="tagger_multiclass")
        gold, predicted = instance._convert_to_iob([[0, 1, 2, 0]], [[0, 1, 2, 0]], ["NEG", "LOCATION", "PERSON"])
        self.assertEqual(gold, [["O", "B-LOCATION", "B-PERSON", "O"]])
        self.assertEqual(gold, predicted)


if __name__ == "__main__":
    unittest.main(verbosity=2)
