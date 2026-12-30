from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from knowledge_core.openai_provider import OpenAIProviderError
from knowledge_core.rag import DEFAULT_EMBEDDING_MODEL, LEXICAL_MODEL
from scripts import rag_perf as perf
from test_rag import Indexes


PROFILE = perf.Profile("test", "gpt-6-luna", "none", "gpt-5.5", "low")
PRICE = perf.rates({"as_of": "2026-12-30", "models": {
    "gpt-6-luna": {"input_usd": "0.1", "output_usd": "0.5", "cache_write_usd": "0.125", "efforts": ["none", "low"]},
    "gpt-5.5": {"input_usd": "5", "output_usd": "30", "efforts": ["low", "medium"]},
    DEFAULT_EMBEDDING_MODEL: {"input_usd": "0.02", "output_usd": 0},
    LEXICAL_MODEL: {"input_usd": "0.4", "output_usd": "1.6"},
}})


class StubClient:
    def __init__(self, *, insufficient=False, verification_error=False):
        self.responses = SimpleNamespace(create=self.complete)
        self.embeddings = SimpleNamespace(create=self.embed)
        self.insufficient = insufficient
        self.verification_error = verification_error
        self.sent = []

    def embed(self, **kwargs):
        self.sent.append(("embedding", kwargs))
        return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1.0, 0.0])],
                               model=kwargs["model"], usage=SimpleNamespace(prompt_tokens=5))

    def complete(self, **kwargs):
        name = kwargs.get("text", {}).get("format", {}).get("name", "lexical")
        self.sent.append((name, kwargs))
        payload = json.loads(kwargs["input"])
        if name == "lexical":
            text = "session resume"
        elif name == "grounded_answer":
            claims = [{"text": "Confirmed.", "evidence": [{"chunk_id": payload["excerpts"][0]["chunk_id"], "block": 1}]}]
            text = json.dumps({"status": "insufficient" if self.insufficient else "answered",
                               "claims": [] if self.insufficient else claims})
        else:
            if self.verification_error:
                raise TimeoutError
            decisions = [{"claim_id": 1, "action": "keep", "reason": "supported", "replacement": None}]
            text = json.dumps({"status": "insufficient" if self.insufficient else "answered",
                               "decisions": [] if self.insufficient else decisions})
        return SimpleNamespace(status="completed", model=kwargs["model"], output_text=text,
                               usage=SimpleNamespace(input_tokens=50, output_tokens=10,
                                                     input_tokens_details=SimpleNamespace(cached_tokens=0),
                                                     output_tokens_details=SimpleNamespace(reasoning_tokens=3)))


class PerfTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.journal = self.root / "ledger.jsonl"

    def test_independent_models_and_efforts_keep_production_limits_and_grounding(self):
        client = StubClient()
        with perf.open_ledger(self.journal, Decimal("2")) as ledger:
            provider = perf.PerfProvider(PROFILE, PRICE, set(PRICE), ledger, client=client)
            with patch.object(perf.rag, "IndexManager", return_value=Indexes()):
                result, timing = perf.bench_query(self.root, PROFILE, provider, "Как запустить Hermes?")
        calls = dict(client.sent)
        self.assertEqual(calls["grounded_answer"]["model"], PROFILE.answer_model)
        self.assertEqual(calls["grounded_answer"]["reasoning"], {"effort": "none"})
        self.assertEqual(calls["grounded_answer"]["max_output_tokens"], 3000)
        self.assertEqual(calls["answer_review"]["model"], PROFILE.verifier_model)
        self.assertEqual(calls["answer_review"]["reasoning"], {"effort": "low"})
        self.assertEqual(calls["answer_review"]["max_output_tokens"], 6000)
        self.assertEqual(calls["embedding"]["model"], DEFAULT_EMBEDDING_MODEL)
        self.assertEqual(calls["lexical"]["model"], LEXICAL_MODEL)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["diagnostics"]["verification"]["model"], PROFILE.verifier_model)
        self.assertEqual(result["claims"][0]["evidence"][0]["quotation"], "Source contains the exact command.")
        self.assertEqual(len(provider.calls), 4)
        self.assertEqual(next(call for call in provider.calls if call["stage"] == "answer")["reasoning_tokens"], 3)
        self.assertIsNotNone(timing["rrf_ms"])
        self.assertIsNotNone(timing["search_wall_ms"])

    def test_provider_error_and_unavailable_mode_never_make_a_substitution(self):
        client = StubClient()
        with perf.open_ledger(self.journal, Decimal("2")) as ledger:
            provider = perf.PerfProvider(PROFILE, PRICE, {PROFILE.verifier_model}, ledger, client=client)
            with self.assertRaisesRegex(OpenAIProviderError, "model_not_listed"):
                provider.answer(perf.SMOKE_QUESTION, perf.SMOKE_CONTEXT, "gpt-5.4")
            provider = perf.PerfProvider({"answer": (PROFILE.answer_model, "max")}, PRICE, set(PRICE), ledger, client=client)
            with self.assertRaisesRegex(OpenAIProviderError, "effort_not_documented"):
                provider.answer(perf.SMOKE_QUESTION, perf.SMOKE_CONTEXT, PROFILE.answer_model)
        self.assertEqual(client.sent, [])
        self.assertEqual(perf.read_rows(self.journal), [])

    def test_budget_guard_blocks_api_and_releases_lock_after_failure(self):
        client = StubClient()
        with self.assertRaisesRegex(OpenAIProviderError, "experiment_budget_limit"):
            with perf.open_ledger(self.journal, Decimal("0.00001")) as ledger:
                provider = perf.PerfProvider(PROFILE, PRICE, set(PRICE), ledger, client=client)
                provider.answer(perf.SMOKE_QUESTION, perf.SMOKE_CONTEXT, PROFILE.answer_model)
        self.assertEqual(client.sent, [])
        self.assertEqual(provider.calls[0]["status"], "blocked_before_api")
        self.assertFalse(self.journal.with_suffix(".lock").exists())

    def test_verification_error_keeps_ledger_reservation_and_hides_draft(self):
        client = StubClient(verification_error=True)
        with perf.open_ledger(self.journal, Decimal("2")) as ledger:
            provider = perf.PerfProvider(PROFILE, PRICE, set(PRICE), ledger, client=client)
            with patch.object(perf.rag, "IndexManager", return_value=Indexes()):
                result, _ = perf.bench_query(self.root, PROFILE, provider, "Как запустить Hermes?")
        self.assertEqual(result["error"], "verification_failed")
        self.assertEqual((result["answer"], result["claims"], result["sources"]), ("", [], []))
        verification = provider.calls[-1]
        self.assertEqual((verification["stage"], verification["input_tokens"]), ("verification", None))
        with perf.open_ledger(self.journal, Decimal("2")) as ledger:
            self.assertEqual(ledger.amounts[verification["ledger_id"]], Decimal(verification["reserved_usd"]))

    def test_unsupported_answer_remains_refusal_after_separate_verifier(self):
        client = StubClient(insufficient=True)
        with perf.open_ledger(self.journal, Decimal("2")) as ledger:
            provider = perf.PerfProvider(PROFILE, PRICE, set(PRICE), ledger, client=client)
            with patch.object(perf.rag, "IndexManager", return_value=Indexes()):
                result, _ = perf.bench_query(self.root, PROFILE, provider, "Какая неподтверждённая настройка доступна?")
        self.assertEqual(result["status"], "insufficient")
        self.assertEqual((result["claims"], result["sources"]), ([], []))
        self.assertEqual(next(item for label, item in client.sent if label == "answer_review")["model"], PROFILE.verifier_model)

    def test_main_workspace_cannot_be_used_as_an_experimental_stand(self):
        with self.assertRaisesRegex(perf.PerfError, "production_stand_forbidden"):
            perf.isolated_stand(perf.ROOT)

    def test_model_inventory_uses_installed_sdk_page_iterator(self):
        import httpx2
        from openai import OpenAI

        def handler(request):
            self.assertEqual(request.url.path, "/v1/models")
            self.assertEqual(request.method, "GET")
            return httpx2.Response(200, json={"object": "list", "data": [
                {"id": "gpt-6-luna", "object": "model", "created": 1, "owned_by": "openai"},
                {"id": "gpt-5.5", "object": "model", "created": 1, "owned_by": "openai"},
            ]})

        client = OpenAI(api_key="local-test", base_url="https://api.openai.com/v1", max_retries=0,
                        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
        output = self.root / "models.jsonl"
        with patch.object(perf.OpenAIProvider, "_new_client", return_value=client):
            self.assertEqual(perf.main(["--output", str(output), "models"]), 0)
        row, = perf.read_rows(output)
        self.assertEqual((row["status"], row["http_status"], row["model_ids"]),
                         ("ok", 200, ["gpt-5.5", "gpt-6-luna"]))


if __name__ == "__main__":
    unittest.main()
