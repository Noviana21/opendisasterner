"""Synthetic CPU tests. No LLaMA/BGE weights, network, or GPU are used."""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("rag_prep_under_test", ROOT / "scripts/prepare_rag_descriptions.py")
rag = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rag)


class MockTeacher:
    calls = []

    def __init__(self, args):
        self.identity = {"test_only": True, "model": "synthetic, no weights"}

    def ask(self, task, data, *, seed, top_p, max_tokens=384, response_schema=None):
        self.calls.append((task, json.loads(json.dumps(data)), top_p))
        if task.startswith("Extract"):
            return {"facts": [
                {"claim": "Floods affect people and places.", "evidence": "Floods affect people and places."},
                {"claim": "An unsupported claim.", "evidence": "This quote never occurs in the document."}]}
        if task.startswith("Generate"):
            return {"text": "QUERY_ONLY_SENTINEL " + data["label"]}
        if "QUERY_ONLY_SENTINEL" in json.dumps(data):
            raise AssertionError("Hypothetical query leaked into generation evidence")
        return {"description": data["label"] + " mentions in disaster contexts.",
                "support_ids": [data["facts"][0]["id"]] if data["facts"] else []}


class MockDense:
    def __init__(self, args):
        pass

    def encode(self, texts):
        result = []
        for text in texts:
            number = int(rag.digest(text)[:6], 16)
            vector = np.array([1.0, (number % 37) / 37, (number % 17) / 17], dtype="float32")
            result.append(vector / np.linalg.norm(vector))
        return np.array(result)


class MockTokenizer:
    def tokenize(self, text):
        return text.split()


class RagPreparationTests(unittest.TestCase):
    def setUp(self):
        temporary_root = (ROOT / "test_work").resolve()
        temporary_root.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="rag_cpu_test_", dir=temporary_root)
        def cleanup():
            if Path(self.temporary.name).resolve().parent != temporary_root:
                raise ValueError("Unexpected temporary test path; refusing cleanup")
            self.temporary.cleanup()
        self.addCleanup(cleanup)
        self.directory = Path(self.temporary.name)
        self.knowledge = self.directory / "knowledge"
        self.knowledge.mkdir()
        paragraphs = ["Floods affect people and places. " + ("Emergency response context. " * 6) + str(i) for i in range(24)]
        (self.knowledge / "source.txt").write_text("\n\n".join(paragraphs), encoding="utf-8")
        rag.write_json(self.knowledge / "sources_manifest.json", [{"text_file": "source.txt", "url": "https://example.invalid/test-only"}])
        self.train = self.directory / "train.parquet"
        rows = [{"record_id": f"test_{label}_{i}", "text": "Example entity", "entities": [
            {"start_char": 8, "end_char": 14, "entity_type": label}]} for label in rag.LABELS for i in range(5)]
        pq.write_table(pa.Table.from_pylist(rows), self.train)
        definitions = self.directory / "labels.json"
        rag.write_json(definitions, {"entity_types": [{"code": label, "description": "Annotation definition of " + label} for label in rag.LABELS]})
        self.args = SimpleNamespace(knowledge_dir=self.knowledge, work_dir=self.directory / "work",
            chunk_chars=260, seed=42, output_dir=self.directory / "rag_output", label_definitions=definitions,
            train_parquet=self.train, ner_tokenizer=self.directory, mode="rag", top_d=20,
            embedding_model="synthetic-test-model", embedding_max_length=1024, max_description_tokens=48)
        MockTeacher.calls = []

    def prepare_index(self):
        with patch.object(rag, "LocalLlama", MockTeacher), patch.object(rag, "DenseEncoder", MockDense), contextlib.redirect_stdout(io.StringIO()):
            rag.extract(self.args)
            rag.build_index(self.args)

    def test_fact_quotes_retrieval_and_all_three_description_stages(self):
        self.prepare_index()
        facts = rag.read_jsonl(self.args.work_dir / "facts.jsonl")
        self.assertEqual(len(facts), 24)
        self.assertTrue(all(len(entry["facts"]) == 1 for entry in facts))
        self.assertTrue(all(entry["source_url"].endswith("test-only") and entry["page"] is None for entry in facts))
        with patch.object(rag, "LocalLlama", MockTeacher), patch.object(rag, "DenseEncoder", MockDense), patch.object(rag, "ner_tokenizer", return_value=MockTokenizer()), contextlib.redirect_stdout(io.StringIO()):
            rag.generate(self.args)
        audit = rag.read_json(self.args.output_dir / "description_audit.json")
        self.assertEqual(len(audit), 30)
        self.assertTrue(all(len(item["retrieved"]) == 20 for item in audit))
        for stage in ["broadscan", "refine", "inference"]:
            values = rag.read_json(self.args.output_dir / f"descriptions_{stage}.json")
            self.assertEqual(set(values), set(rag.LABELS))
        for task, data, top_p in MockTeacher.calls:
            if task.startswith("Write"):
                self.assertEqual(len(data["train_examples"]), 5 if "Inference:" in task else 0)
                self.assertEqual(top_p, 1.0)
            else:
                self.assertEqual(top_p, .9)
        with self.assertRaises(FileExistsError):
            rag.generate(self.args)

    def test_modified_index_rejected_before_loading_models(self):
        self.prepare_index()
        path = self.args.work_dir / "facts.jsonl"
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with patch.object(rag, "ner_tokenizer", return_value=MockTokenizer()), patch.object(rag, "LocalLlama") as teacher, patch.object(rag, "DenseEncoder") as dense:
            with self.assertRaisesRegex(ValueError, "Index/embedding"):
                rag.generate(self.args)
            teacher.assert_not_called()
            dense.assert_not_called()

    def test_heldout_and_augmented_examples_rejected(self):
        heldout = self.directory / "validation.parquet"
        heldout.write_bytes(self.train.read_bytes())
        with self.assertRaisesRegex(ValueError, "original train"):
            rag.train_examples(heldout, 42)
        table = pq.read_table(self.train)
        pq.write_table(table.append_column("is_augmented", pa.array([False] * len(table))), self.train)
        with self.assertRaisesRegex(ValueError, "unaugmented"):
            rag.train_examples(self.train, 42)

    def test_no_rag_is_explicit_and_needs_no_index(self):
        self.args.mode = "no-rag"
        with patch.object(rag, "LocalLlama", MockTeacher), patch.object(rag, "DenseEncoder") as dense, patch.object(rag, "ner_tokenizer", return_value=MockTokenizer()), contextlib.redirect_stdout(io.StringIO()):
            rag.generate(self.args)
            dense.assert_not_called()
        manifest = rag.read_json(self.args.output_dir / "description_manifest.json")
        self.assertFalse(manifest["rag_applied"])
        self.assertEqual(manifest["retrieval_D"], 0)
        self.assertEqual(manifest["description_stages"], ["broadscan", "refine", "inference"])

    def test_too_long_description_is_not_silently_truncated(self):
        self.args.mode = "no-rag"
        tokenizer = MockTokenizer()
        tokenizer.tokenize = lambda text: ["piece"] * 49
        with patch.object(rag, "LocalLlama", MockTeacher), patch.object(rag, "ner_tokenizer", return_value=tokenizer):
            with self.assertRaisesRegex(ValueError, "No silent truncation"):
                rag.generate(self.args)
        self.assertFalse((self.args.output_dir / "descriptions_broadscan.json").exists())

    def test_sampling_settings_and_cache_are_part_of_request(self):
        class FakeChat:
            calls = []
            def tokenize(self, value):
                return list(value)
            def create_chat_completion(self, **kwargs):
                self.calls.append(kwargs)
                return {"choices": [{"message": {"content": '{"text":"synthetic result"}'}}]}
        teacher = rag.LocalLlama.__new__(rag.LocalLlama)
        teacher.model = FakeChat()
        teacher.identity = {"test_only": True}
        teacher.cache = self.directory
        teacher.context = 8192
        a = teacher.ask("test", {"text": "test"}, seed=42, top_p=.9)
        b = teacher.ask("test", {"text": "test"}, seed=42, top_p=.9)
        self.assertEqual(a, b)
        self.assertEqual(len(teacher.model.calls), 1)
        request = teacher.model.calls[0]
        self.assertEqual((request["temperature"], request["top_p"], request["top_k"], request["min_p"]), (.5, .9, 0, 0.0))
        teacher.ask("test", {"text": "test"}, seed=43, top_p=.9)
        self.assertEqual(len(teacher.model.calls), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
