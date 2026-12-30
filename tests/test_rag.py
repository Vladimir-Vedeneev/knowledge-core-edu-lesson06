import unittest
from pathlib import Path

from knowledge_core.openai_provider import OpenAIProviderError
from knowledge_core.rag import InvalidQuestion, RagService


class Provider:
    def __init__(self):
        self.embedded = []
        self.received_context = None
        self.translation_model = None
        self.answer_model = None
        self.review = None
        self.review_payload = None
        self.review_error = False
        self.answer_payload = {"status": "answered", "claims": [{"text": "Confirmed.", "evidence": [
            {"chunk_id": "valid", "block": 1},
        ]}]}
        self.embedding_error = False

    def embed(self, texts, model):
        self.embedded.extend(texts)
        if self.embedding_error:
            raise OpenAIProviderError("timeout")
        return [[1.0, 0.0]]

    def lexical_query(self, question, model):
        self.translation_model = model
        return "resume session /continue"

    def answer(self, question, context, model):
        self.received_context = context
        self.answer_model = model
        return self.answer_payload

    def review_answer(self, question, context, draft, model):
        self.review = (question, context, draft, model)
        if self.review_error:
            raise OpenAIProviderError("timeout")
        if self.review_payload is not None:
            return self.review_payload
        return {"status": draft["status"], "decisions": [
            {"claim_id": index, "action": "keep", "reason": "supported", "replacement": None}
            for index in range(1, len(draft["claims"]) + 1)
        ]}


def chunk(chunk_id, text):
    return {"chunk_id": chunk_id, "document_id": "one", "section_path": ["Usage"],
            "source_locator": "https://example.invalid/one.md#L1-L2", "version": "v1",
            "duplicate_of": None, "token_estimate": 50, "text": text}


class Indexes:
    status = {"snapshot_id": 5}

    def __init__(self):
        self.chunks_by_id = {"valid": chunk("valid", "Source contains the exact command."),
                             "unselected": chunk("unselected", "This was not selected.")}
        self.lexical_query = None
        self.similarity = 0.7
        self.lexical_matches = True

    def open(self, model):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def vector_search(self, vector, top):
        return [{"chunk_id": "valid", "rank": 1, "score": self.similarity}]

    def lexical_search(self, query, top):
        self.lexical_query = query
        if not self.lexical_matches:
            return []
        return [{"chunk_id": "valid", "rank": 1, "score": 1.4}]


class RagServiceTest(unittest.TestCase):
    def setUp(self):
        self.provider = Provider()
        self.indexes = Indexes()
        self.rag = RagService(Path.cwd(), provider=self.provider)
        self.rag.indexes = self.indexes

    def test_both_channels_and_only_selected_context(self):
        result = self.rag.query("Как возобновить сеанс?")
        self.assertEqual(result["status"], "answered")
        self.assertEqual([source["chunk_id"] for source in result["sources"]], ["valid"])
        self.assertEqual(self.provider.embedded, ["Как возобновить сеанс?"])
        self.assertEqual(self.indexes.lexical_query, "Как возобновить сеанс?\nresume session /continue")
        self.assertEqual(self.provider.translation_model, "gpt-4.1-mini")
        self.assertEqual(self.provider.answer_model, "gpt-5.4")
        self.assertEqual(self.provider.review, (result["question"], self.provider.received_context,
                                               self.provider.answer_payload, "gpt-5.5"))
        self.assertEqual([item["chunk_id"] for item in self.provider.received_context], ["valid"])
        self.assertEqual(result["claims"][0]["evidence"][0]["quotation"], "Source contains the exact command.")
        self.assertEqual(result["diagnostics"]["snapshot"]["snapshot_id"], 5)

    def test_only_verified_claims_are_shown(self):
        self.provider.answer_payload["claims"][0]["text"] = "The limit is 99 days."
        self.provider.answer_payload["claims"].append({"text": "Unrequested operational advice.", "evidence": [
            {"chunk_id": "valid", "block": 1},
        ]})
        revised = {"text": "Use the confirmed command.", "evidence": [{"chunk_id": "valid", "block": 1}]}
        self.provider.review_payload = {"status": "answered", "decisions": [
            {"claim_id": 2, "action": "drop", "reason": "irrelevant", "replacement": None},
            {"claim_id": 1, "action": "revise", "reason": "value_mismatch", "replacement": revised},
        ]}
        result = self.rag.query("What is the command?")
        self.assertEqual(result["answer"], revised["text"])
        self.assertEqual([claim["text"] for claim in result["claims"]], [revised["text"]])
        self.assertNotIn("99 days", str(result))
        self.assertNotIn("Unrequested operational advice", str(result))
        self.assertEqual([row["action"] for row in result["diagnostics"]["verification"]["decisions"]],
                         ["revise", "drop"])

    def test_verification_errors_never_publish_draft(self):
        self.provider.review_error = True
        result = self.rag.query("/continue")
        self.assertEqual(result["error"], "verification_failed")
        self.assertEqual(result["diagnostics"]["verification"]["error"], "timeout")
        self.assertEqual((result["answer"], result["claims"], result["sources"]), ("", [], []))

        self.provider.review_error = False
        self.provider.review_payload = {"status": "answered", "decisions": []}
        result = self.rag.query("/continue")
        self.assertEqual(result["diagnostics"]["verification"]["error"], "incomplete_verification")
        self.assertEqual(result["claims"], [])

    def test_verifier_cannot_add_evidence_from_unselected_context(self):
        self.provider.review_payload = {"status": "answered", "decisions": [{
            "claim_id": 1, "action": "revise", "reason": "missing_condition",
            "replacement": {"text": "Revised.", "evidence": [{"chunk_id": "unselected", "block": 1}]},
        }]}
        result = self.rag.query("/continue")
        self.assertEqual(result["error"], "verification_failed")
        self.assertEqual(result["diagnostics"]["verification"]["error"], "unconfirmed_citation")
        self.assertEqual(result["claims"], [])

    def test_bm25_runs_even_after_vector_error(self):
        self.provider.embedding_error = True
        result = self.rag.query("/continue")
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["diagnostics"]["vector"]["error"], "timeout")
        self.assertEqual(result["diagnostics"]["bm25"]["state"], "ok")
        self.assertIsNone(self.provider.received_context)

    def test_context_rejects_invented_block_and_unselected_source(self):
        evidence = self.provider.answer_payload["claims"][0]["evidence"][0]
        for chunk_id, block in (("valid", 5), ("unselected", 1)):
            with self.subTest(chunk_id=chunk_id):
                evidence.update(chunk_id=chunk_id, block=block)
                result = self.rag.query("/continue")
                self.assertEqual(result["error"], "unconfirmed_citation")
                self.assertEqual(result["sources"], [])

    def test_model_abstains_with_supported_search_and_gate_abstains_without_it(self):
        self.provider.answer_payload = {"status": "insufficient", "claims": []}
        self.assertEqual(self.rag.query("outside question")["diagnostics"]["reason"], "context_insufficient")
        self.assertEqual(self.provider.review[2], self.provider.answer_payload)
        self.indexes.lexical_matches = False
        self.indexes.similarity = 0.1
        self.provider.received_context = None
        self.assertEqual(self.rag.query("outside question")["diagnostics"]["reason"], "retrieval_floor")
        self.assertIsNone(self.provider.received_context)

    def test_rejects_private_path_before_any_provider_request(self):
        with self.assertRaises(InvalidQuestion):
            self.rag.query("Summarize %5Fprivate_corporate/test.md")
        self.assertFalse(self.provider.embedded)
