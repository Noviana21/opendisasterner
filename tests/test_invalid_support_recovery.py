"""Regression for the observed cached REQUEST response containing numeric 507.

Synthetic/mock generation only; no teacher/embedding weights, network, or GPU.
"""
import contextlib
import copy
import io
import json
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import test_rag_preparation as base
MockDense, MockTeacher, MockTokenizer, rag = base.MockDense, base.MockTeacher, base.MockTokenizer, base.rag


class InvalidSupportRecoveryTests(unittest.TestCase):
    setUp = base.RagPreparationTests.setUp
    prepare_index = base.RagPreparationTests.prepare_index

    def test_observed_numeric_507_is_rejected_without_rewriting_response(self):
        result = {"description": "A request for aid or assistance after a disaster.",
                  "support_ids": ["097f5a7891f6c1d02440586b", 507]}
        original = copy.deepcopy(result)
        _, _, _, errors = rag.check_description_response(
            result, {"097f5a7891f6c1d02440586b"}, MockTokenizer(), 48)
        self.assertTrue(any("507" in error for error in errors))
        self.assertEqual(result, original)

    def test_invalid_support_shapes_and_unhashable_items_are_rejected(self):
        for value in [None, "known", 507, [507], [["known"]], [{"id": "known"}], ["unretrieved"]]:
            with self.subTest(support_ids=value):
                _, _, _, errors = rag.check_description_response(
                    {"description": "A valid description.", "support_ids": value},
                    {"known"}, MockTokenizer(), 48)
                self.assertTrue(errors)

    def test_repair_schema_restricts_ids_to_retrieval_and_handles_no_rag(self):
        schema = rag.description_response_schema({"known_a", "known_b"})
        self.assertEqual(schema["properties"]["support_ids"]["items"],
                         {"type": "string", "enum": ["known_a", "known_b"]})
        self.assertEqual(rag.description_response_schema(set())["properties"]["support_ids"]["maxItems"], 0)

    def test_request_failure_retries_with_feedback_schema_and_new_seed(self):
        self.prepare_index()
        repair_calls = []
        class RecoveringTeacher(MockTeacher):
            def ask(inner, task, data, *, seed, top_p, max_tokens=384, response_schema=None):
                if task.startswith("Write") and "BroadScan:" in task and data["label"] == "REQUEST":
                    if "validation_feedback" not in data:
                        return {"description": "This invalid answer must not be accepted.",
                                "support_ids": [data["facts"][0]["id"], 507]}
                    repair_calls.append({"seed": seed, "top_p": top_p, "schema": response_schema,
                                         "feedback": data["validation_feedback"]})
                return super().ask(task, data, seed=seed, top_p=top_p, max_tokens=max_tokens)
        with patch.object(rag, "LocalLlama", RecoveringTeacher), patch.object(rag, "DenseEncoder", MockDense), patch.object(rag, "ner_tokenizer", return_value=MockTokenizer()), contextlib.redirect_stdout(io.StringIO()):
            rag.generate(self.args)
        self.assertEqual(len(repair_calls), 1)
        self.assertEqual((repair_calls[0]["seed"], repair_calls[0]["top_p"]), (10046, 1.0))
        self.assertEqual(repair_calls[0]["schema"]["properties"]["support_ids"]["items"]["enum"],
                         repair_calls[0]["feedback"]["allowed_support_ids"])
        audit = rag.read_json(self.args.output_dir / "description_audit.json")
        request = next(item for item in audit if item["phase"] == "broadscan" and item["label"] == "REQUEST")
        self.assertEqual(request["attempts_used"], 2)
        self.assertTrue(request["response_schema_constrained"])
        self.assertNotIn(507, request["support_ids"])
        self.assertNotIn("invalid answer", request["description"])
        log = rag.read_jsonl(self.args.work_dir / "generation_validation_failures.jsonl")
        self.assertEqual(log[0]["response"]["support_ids"][-1], 507)

    def test_persistent_invalid_responses_fail_after_three_attempts(self):
        self.args.mode = "no-rag"
        calls = []
        class AlwaysInvalid(MockTeacher):
            def ask(inner, task, data, *, seed, top_p, max_tokens=384, response_schema=None):
                if task.startswith("Write"):
                    calls.append(seed)
                    return {"description": "Invalid citation.", "support_ids": [507]}
                return super().ask(task, data, seed=seed, top_p=top_p, max_tokens=max_tokens)
        with patch.object(rag, "LocalLlama", AlwaysInvalid), patch.object(rag, "ner_tokenizer", return_value=MockTokenizer()), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "after 3 attempts"):
                rag.generate(self.args)
        self.assertEqual(calls, [42, 10042, 20042])
        self.assertFalse((self.args.output_dir / "descriptions_broadscan.json").exists())
        self.assertEqual(len(rag.read_jsonl(self.args.work_dir / "generation_validation_failures.jsonl")), 3)

    def test_legacy_cache_key_is_preserved_for_initial_request(self):
        class NoGenerate:
            def tokenize(self, value):
                return [1]
            def create_chat_completion(self, **kwargs):
                raise AssertionError("A cached initial response must not be generated again")
        teacher = rag.LocalLlama.__new__(rag.LocalLlama)
        teacher.model, teacher.cache, teacher.context = NoGenerate(), self.directory, 8192
        teacher.identity = {"test_only": "legacy identity"}
        task, data = "Original task", {"label": "LOCATION"}
        sampling = {"temperature": .5, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
                    "typical_p": 1.0, "repeat_penalty": 1.0, "frequency_penalty": 0.0,
                    "presence_penalty": 0.0, "seed": 42, "max_tokens": 512}
        key = rag.digest([teacher.identity, rag.SYSTEM, task, data, sampling])
        response = {"description": "A valid cached description.", "support_ids": []}
        rag.write_json(self.directory / f"{key}.json", response)
        self.assertEqual(teacher.ask(task, data, seed=42, top_p=1.0, max_tokens=512), response)

    def test_schema_is_forwarded_to_llama_and_changes_cache_key(self):
        class FakeChat:
            calls = []
            def tokenize(self, value):
                return [1]
            def create_chat_completion(self, **kwargs):
                self.calls.append(kwargs)
                return {"choices": [{"message": {"content": '{"description":"Valid","support_ids":[]}'}}]}
        teacher = rag.LocalLlama.__new__(rag.LocalLlama)
        teacher.model, teacher.cache, teacher.context = FakeChat(), self.directory, 8192
        teacher.identity = {"test_only": "schema identity"}
        first, second = rag.description_response_schema({"a"}), rag.description_response_schema({"b"})
        teacher.ask("test", {}, seed=42, top_p=1.0, response_schema=first)
        teacher.ask("test", {}, seed=42, top_p=1.0, response_schema=first)
        teacher.ask("test", {}, seed=42, top_p=1.0, response_schema=second)
        self.assertEqual(len(teacher.model.calls), 2)
        self.assertEqual(teacher.model.calls[0]["response_format"]["schema"], first)


if __name__ == "__main__":
    unittest.main(verbosity=2)
