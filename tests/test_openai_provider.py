import json
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

from knowledge_core.openai_provider import REVIEW_REASONS, OpenAIProvider, OpenAIProviderError, evidence_blocks


def embedding_response(*vectors, prompt_tokens=4):
    return SimpleNamespace(
        data=[SimpleNamespace(index=index, embedding=vector) for index, vector in vectors],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens),
    )


def text_response(output, *, status="completed", input_tokens=13, output_tokens=5):
    return SimpleNamespace(
        output_text=output,
        status=status,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def review_fixture():
    context = [
        {
            "chunk_id": "controls:001", "section_path": ["Power switch"], "version": "v2",
            "source_locator": "https://example.test/#controls",
            "text": "The switch starts the fan.\n\nIn silent mode the switch starts the fan only after the lid closes.",
            "local_metadata": "not for the provider",
        },
        {
            "chunk_id": "controls:002", "section_path": ["Status light"], "version": "v2",
            "source_locator": "https://example.test/#light", "text": "The status light is blue.",
        },
    ]
    draft = {"status": "answered", "claims": [
        {"text": "The switch starts the fan immediately.", "evidence": [{"chunk_id": "controls:001", "block": 1}]},
        {"text": "The status light is blue.", "evidence": [{"chunk_id": "controls:002", "block": 1}]},
    ]}
    return context, draft


class OpenAIProviderTests(unittest.TestCase):
    def setUp(self):
        self.client = SimpleNamespace(
            embeddings=SimpleNamespace(create=Mock()),
            responses=SimpleNamespace(create=Mock()),
        )
        self.provider = OpenAIProvider(client=self.client)

    def test_sdk_uses_process_key_or_explicit_key_and_pins_endpoint(self):
        sdk = SimpleNamespace(OpenAI=Mock(), DefaultHttpxClient=Mock())
        environment = SimpleNamespace(environ={
            "OPENAI_API_KEY": " process-fixture ",
            "OPENAI_BASE_URL": "https://example.test/v1",
        })
        with patch.dict(sys.modules, openai=sdk), patch("knowledge_core.openai_provider.os", environment):
            OpenAIProvider()
            OpenAIProvider(" explicit-fixture ")

        for call, key in zip(sdk.OpenAI.call_args_list, ("process-fixture", "explicit-fixture"), strict=True):
            self.assertEqual(call.kwargs, {
                "api_key": key,
                "base_url": "https://api.openai.com/v1",
                "max_retries": 0,
                "timeout": 60.0,
                "default_headers": {"Authorization": f"Bearer {key}"},
                "http_client": sdk.DefaultHttpxClient.return_value,
            })
        self.assertEqual(sdk.DefaultHttpxClient.call_count, 2)
        sdk.DefaultHttpxClient.assert_called_with(follow_redirects=False)

    def test_empty_key_and_missing_sdk_are_distinct(self):
        environment = SimpleNamespace(environ={"OPENAI_ADMIN_KEY": "unused-fixture"})
        with patch("knowledge_core.openai_provider.os", environment), patch.dict(sys.modules, openai=None):
            for key, reason in ((None, "missing_api_key"), (" ", "missing_api_key"), ("fixture", "sdk_unavailable")):
                with self.subTest(reason=reason), self.assertRaises(OpenAIProviderError) as caught:
                    OpenAIProvider(key)
                self.assertEqual(caught.exception.reason, reason)
                self.assertIsNone(caught.exception.__context__)

    def test_embedding_uses_requested_model_and_orders_by_response_index(self):
        self.client.embeddings.create.return_value = embedding_response((1, [3.0, 4]), (0, [1, 2.0]))
        self.assertEqual(self.provider.embed(["first", "second"], "embedding-fixture"), [[1.0, 2.0], [3.0, 4.0]])
        self.client.embeddings.create.assert_called_once_with(
            input=["first", "second"], model="embedding-fixture", encoding_format="float",
        )
        self.assertEqual(self.provider.embed([], "embedding-fixture"), [])
        self.assertEqual(self.provider.usage()["input_tokens"], 4)
        self.assertEqual(self.provider.usage()["embedding_calls"], 1)

    def test_rejects_bad_embedding_count_index_dimensions_and_values(self):
        scenarios = (
            ((0, [1]),),
            ((0, [1]), (0, [2])),
            ((0, [1]), (2, [2])),
            ((False, [1]), (1, [2])),
            ((0, [1]), (1, [2, 3])),
            ((0, []), (1, [])),
            ((0, [1]), (1, [float("nan")])),
            ((0, [1]), (1, [float("inf")])),
            ((0, [1]), (1, [True])),
            ((0, [1]), (1, [10**1000])),
        )
        for vectors in scenarios:
            with self.subTest(vectors=vectors):
                self.client.embeddings.create.return_value = embedding_response(*vectors)
                with self.assertRaisesRegex(OpenAIProviderError, "^invalid_response$"):
                    self.provider.embed(["first", "second"], "embedding-fixture")

    def test_translation_uses_lexical_instructions_and_no_document_context(self):
        question = "Как исправить `hermes doctor` ошибку HTTP 429?"
        self.client.responses.create.return_value = text_response("hermes doctor HTTP 429 error")
        self.assertEqual(self.provider.lexical_query(question, "translation-fixture"), "hermes doctor HTTP 429 error")
        request = self.client.responses.create.call_args.kwargs
        self.assertEqual(json.loads(request["input"]), {"question": question})
        self.assertEqual(request["model"], "translation-fixture")
        self.assertIn("Preserve distinct product names", request["instructions"])
        self.assertIn("Do not answer", request["instructions"])
        self.assertIs(request["store"], False)
        self.assertEqual(request["max_output_tokens"], 120)

    def test_response_uses_only_selected_context_fields_and_strict_schema(self):
        first = {
            "chunk_id": "guide:001", "section_path": ["Setup"], "source_locator": "https://example.test/#setup",
            "version": "v1", "text": "Introduction\n\nRun `hermes doctor`.", "not_for_provider": "extra fixture field",
        }
        second = {**first, "chunk_id": "guide:002", "text": "Run `hermes setup`."}
        answer = {"status": "answered", "claims": [{
            "text": "The guides disagree on which command to run.",
            "evidence": [
                {"chunk_id": first["chunk_id"], "block": 2},
                {"chunk_id": second["chunk_id"], "block": 1},
            ],
        }]}
        self.client.responses.create.return_value = text_response(json.dumps(answer))
        self.assertEqual(self.provider.answer("Which command?", [first, second], "gpt-4.1-mini"), answer)
        self.client.responses.create.assert_called_once()
        request = self.client.responses.create.call_args.kwargs
        excerpts = json.loads(request["input"])["excerpts"]
        self.assertEqual([item["chunk_id"] for item in excerpts], [first["chunk_id"], second["chunk_id"]])
        self.assertEqual(excerpts[0], {
            "chunk_id": first["chunk_id"], "section_path": first["section_path"],
            "source_locator": first["source_locator"], "version": first["version"],
            "evidence_blocks": [
                {"block": 1, "text": "Introduction"},
                {"block": 2, "text": "Run `hermes doctor`."},
            ],
        })
        self.assertEqual(excerpts[1]["evidence_blocks"], [{"block": 1, "text": second["text"]}])
        self.assertEqual(request["model"], "gpt-4.1-mini")
        self.assertIs(request["store"], False)
        self.assertEqual(request["max_output_tokens"], 1400)
        self.assertNotIn("reasoning", request)
        answer_format = request["text"]["format"]
        self.assertEqual(answer_format["type"], "json_schema")
        self.assertIs(answer_format["strict"], True)
        self.assertEqual(answer_format["schema"]["properties"]["status"]["enum"], ["answered", "insufficient"])
        evidence_schema = answer_format["schema"]["properties"]["claims"]["items"]["properties"]["evidence"]["items"]
        self.assertEqual(evidence_schema["properties"], {"chunk_id": {"type": "string"}, "block": {"type": "integer"}})
        self.assertIn("explicitly label the disagreement", request["instructions"])

    def test_gpt_5_4_uses_one_response_with_bounded_reasoning(self):
        answer = {"status": "insufficient", "claims": []}
        self.client.responses.create.return_value = text_response(json.dumps(answer))
        for model in ("gpt-5.4", "gpt-5.4-2026-03-05"):
            with self.subTest(model=model):
                self.client.responses.create.reset_mock()
                self.assertEqual(self.provider.answer("Question", [], model), answer)
                self.client.responses.create.assert_called_once()
                request = self.client.responses.create.call_args.kwargs
                self.assertEqual(request["model"], model)
                self.assertEqual(request["reasoning"], {"effort": "medium"})
                self.assertEqual(request["max_output_tokens"], 3000)
                self.assertIs(request["store"], False)

    def test_review_has_independent_strict_request_with_original_draft_and_same_context(self):
        context, draft = review_fixture()
        question = "What does the switch do in silent mode?"
        review = {"status": "answered", "decisions": [
            {"claim_id": 2, "action": "drop", "reason": "irrelevant", "replacement": None},
            {"claim_id": 1, "action": "revise", "reason": "missing_condition", "replacement": {
                "text": "In silent mode, the switch starts the fan only after the lid closes.",
                "evidence": [{"chunk_id": "controls:001", "block": 2}],
            }},
        ]}
        model = "gpt-5.5"
        self.client.responses.create.side_effect = [text_response(json.dumps(draft)), text_response(json.dumps(review))]
        generated = self.provider.answer(question, context, model)
        self.assertEqual(self.provider.review_answer(question, context, generated, model), review)
        generation_call, review_call = self.client.responses.create.call_args_list
        request = review_call.kwargs
        self.assertEqual(json.loads(request["input"]), {
            "question": question,
            "excerpts": json.loads(generation_call.kwargs["input"])["excerpts"],
            "draft_claims": [{"claim_id": 1, **draft["claims"][0]}, {"claim_id": 2, **draft["claims"][1]}],
        })
        self.assertNotEqual(request["instructions"], generation_call.kwargs["instructions"])
        self.assertNotIn("tools", request)
        self.assertEqual(request["model"], model)
        self.assertEqual(request["reasoning"], {"effort": "medium"})
        self.assertEqual(request["max_output_tokens"], 6000)
        self.assertEqual(request["timeout"], 90.0)
        self.assertIs(request["store"], False)
        review_format = request["text"]["format"]
        self.assertEqual(review_format["type"], "json_schema")
        self.assertIs(review_format["strict"], True)
        schema = review_format["schema"]
        self.assertIs(schema["additionalProperties"], False)
        self.assertEqual(schema["properties"]["status"]["enum"], ["answered", "insufficient"])
        decision_schema = schema["properties"]["decisions"]["items"]
        self.assertIs(decision_schema["additionalProperties"], False)
        self.assertEqual(set(decision_schema["required"]), {"claim_id", "action", "reason", "replacement"})
        decision_fields = decision_schema["properties"]
        self.assertEqual(decision_fields["claim_id"], {"type": "integer"})
        self.assertEqual(decision_fields["action"]["enum"], ["keep", "revise", "drop"])
        self.assertEqual(decision_fields["reason"]["enum"], list(REVIEW_REASONS))
        null, replacement = decision_fields["replacement"]["anyOf"]
        self.assertEqual(null, {"type": "null"})
        evidence = replacement["properties"]["evidence"]["items"]
        self.assertEqual(evidence["properties"], {"chunk_id": {"type": "string"}, "block": {"type": "integer"}})

    def test_review_request_checks_conflicts_before_and_after_individual_claims(self):
        context, draft = review_fixture()
        review = {"status": "insufficient", "decisions": [
            {"claim_id": 1, "action": "drop", "reason": "source_conflict", "replacement": None},
            {"claim_id": 2, "action": "drop", "reason": "irrelevant", "replacement": None},
        ]}
        self.client.responses.create.return_value = text_response(json.dumps(review))
        self.provider.review_answer("Question", context, draft, "answer-fixture")
        self.client.responses.create.assert_called_once()
        instructions = self.client.responses.create.call_args.kwargs["instructions"]
        self.assertIn("which facts the relevant accounts share and which behavior they dispute in the same scope", instructions)
        self.assertIn("Even if a claim cites only one source, check nearby and other selected passages", instructions)
        self.assertIn("explicit attribution to its supporting guide or section in the same claim", instructions)
        self.assertIn("mention of the opposing account elsewhere does not qualify a blanket claim", instructions)
        self.assertIn("read all retained and revised claims together as one answer", instructions)
        self.assertIn("unqualified only, never, always and more implicit generalizations", instructions)

    def test_review_accepts_insufficient_with_partial_or_no_retained_claims(self):
        context, draft = review_fixture()
        first = {"claim_id": 1, "action": "drop", "reason": "unsupported", "replacement": None}
        keep = {"claim_id": 2, "action": "keep", "reason": "supported", "replacement": None}
        drop = {**keep, "action": "drop", "reason": "irrelevant"}
        for second in (keep, drop):
            with self.subTest(second=second):
                review = {"status": "insufficient", "decisions": [first, second]}
                self.client.responses.create.return_value = text_response(json.dumps(review))
                self.assertEqual(self.provider.review_answer("Question", context, draft, "answer-fixture"), review)
        self.assertNotIn("reasoning", self.client.responses.create.call_args.kwargs)

    def test_review_checks_empty_draft_and_fails_closed_if_it_finds_an_answer(self):
        context, _ = review_fixture()
        draft = {"status": "insufficient", "claims": []}
        review = {"status": "insufficient", "decisions": []}
        self.client.responses.create.side_effect = [
            text_response(json.dumps(review)),
            text_response(json.dumps({**review, "status": "answered"})),
        ]
        self.assertEqual(self.provider.review_answer("Question", context, draft, "answer-fixture"), review)
        request = self.client.responses.create.call_args.kwargs
        self.assertEqual(json.loads(request["input"])["draft_claims"], [])
        with self.assertRaisesRegex(OpenAIProviderError, "^invalid_response$"):
            self.provider.review_answer("Question", context, draft, "answer-fixture")
        self.assertEqual(self.provider.usage()["verification_calls"], 2)

    def test_review_rejects_invalid_coverage_actions_replacements_and_pointers(self):
        context, draft = review_fixture()
        keep = {"claim_id": 1, "action": "keep", "reason": "supported", "replacement": None}
        drop = {"claim_id": 2, "action": "drop", "reason": "irrelevant", "replacement": None}
        revise = {**keep, "action": "revise", "reason": "unsupported"}
        valid_claim = {"text": "A claim.", "evidence": [{"chunk_id": "controls:001", "block": 2}]}
        invalid_evidence = (
            {"chunk_id": "outside-context", "block": 1},
            {"chunk_id": "controls:001", "block": 3},
            {"chunk_id": "controls:001", "block": True},
            {"chunk_id": "controls:001", "block": "1"},
            {"chunk_id": "controls:001", "block": 1, "quotation": "do not trust model quotes"},
        )
        invalid_decisions = (
            [], [keep], [keep, {**drop, "claim_id": 1}], [keep, {**drop, "claim_id": 3}],
            [{**keep, "claim_id": True}, drop], [{**keep, "claim_id": "1"}, drop],
            [{**keep, "action": "accept"}, drop], [{**keep, "reason": "wrong"}, drop],
            [{**keep, "extra": "field"}, drop], [{**keep, "replacement": valid_claim}, drop],
            [keep, {**drop, "replacement": valid_claim}], [revise, drop],
            [{**revise, "replacement": {**valid_claim, "evidence": []}}, drop],
            [{**revise, "replacement": {**valid_claim, "text": " "}}, drop],
            *([{**revise, "replacement": {**valid_claim, "evidence": [pointer]}}, drop] for pointer in invalid_evidence),
            [{**drop, "claim_id": 1}, drop],
        )
        for decisions in invalid_decisions:
            with self.subTest(decisions=decisions):
                review = {"status": "answered", "decisions": decisions}
                self.client.responses.create.return_value = text_response(json.dumps(review))
                with self.assertRaisesRegex(OpenAIProviderError, "^invalid_response$"):
                    self.provider.review_answer("Question", context, draft, "answer-fixture")
        self.client.responses.create.return_value = text_response(json.dumps({
            "status": "answered", "decisions": [keep, drop],
        }))
        with self.assertRaisesRegex(OpenAIProviderError, "^invalid_response$"):
            self.provider.review_answer("Question", context[1:], draft, "answer-fixture")

    def test_review_malformed_output_and_sdk_failure_are_sanitized(self):
        context, draft = review_fixture()
        for response in (
            text_response("fixture private response"),
            text_response("", status="incomplete"),
            text_response('{"status":"unknown","decisions":[]}'),
            text_response('{"status":"answered","decisions":[],"extra":true}'),
        ):
            self.client.responses.create.return_value = response
            with self.assertRaisesRegex(OpenAIProviderError, "^invalid_response$") as caught:
                self.provider.review_answer("Question", context, draft, "answer-fixture")
            self.assertIsNone(caught.exception.__context__)
        invalid_draft = {**draft, "confidence": "metadata"}
        self.client.responses.create.reset_mock()
        with self.assertRaisesRegex(OpenAIProviderError, "^invalid_response$"):
            self.provider.review_answer("Question", context, invalid_draft, "answer-fixture")
        self.client.responses.create.assert_not_called()
        self.client.responses.create.side_effect = TimeoutError("fixture private error")
        with self.assertRaisesRegex(OpenAIProviderError, "^timeout$") as caught:
            self.provider.review_answer("Question", context, draft, "answer-fixture")
        self.assertIsNone(caught.exception.__context__)
        usage = self.provider.usage()
        self.assertEqual(usage["verification_calls"], 5)
        self.assertEqual(usage["input_tokens"], 4 * 13)
        self.assertEqual(usage["output_tokens"], 4 * 5)

    def test_review_reports_output_limit_without_using_partial_content(self):
        context, draft = review_fixture()
        response = text_response("partial response", status="incomplete")
        response.incomplete_details = SimpleNamespace(reason="max_output_tokens")
        self.client.responses.create.return_value = response
        with self.assertRaisesRegex(OpenAIProviderError, "^response_output_limit$"):
            self.provider.review_answer("Question", context, draft, "answer-fixture")
        self.client.responses.create.assert_called_once()

    def test_evidence_blocks_keep_original_line_breaks_and_indentation(self):
        first = "Original text.\r\n    Indented command"
        second = "A second block.\nWith trailing whitespace."
        self.assertEqual(evidence_blocks(f"\r\n  {first}\r\n \t\r\n\r\n{second} \t\n"), [first, second])
        self.assertEqual(evidence_blocks("\t\r\n \n"), [])

    def test_handles_insufficient_and_rejects_malformed_replies(self):
        insufficient = {"status": "insufficient", "claims": []}
        self.client.responses.create.return_value = text_response(json.dumps(insufficient))
        self.assertEqual(self.provider.answer("Question", [], "answer-fixture"), insufficient)
        for result in (
            text_response("fixture private payload"),
            text_response("", status="incomplete"),
            text_response(json.dumps({"status": "answered", "claims": []})),
            text_response(json.dumps({"status": "insufficient", "claims": [1]})),
            text_response(json.dumps({"status": "answered", "claims": [{"text": "Claim", "evidence": []}]})),
            text_response(json.dumps({"status": "answered", "claims": [
                {"text": "Claim", "evidence": [{"chunk_id": "id", "block": 1}]},
            ] * 9})),
            *(
                text_response(json.dumps({"status": "answered", "claims": [{"text": "Claim", "evidence": [pointer]}]}))
                for pointer in (
                    {"chunk_id": "id", "block": 0},
                    {"chunk_id": "id", "block": True},
                    {"chunk_id": "id", "block": "1"},
                    {"chunk_id": "id", "quotation": "quote"},
                )
            ),
        ):
            with self.subTest(result=result):
                self.client.responses.create.return_value = result
                with self.assertRaises(OpenAIProviderError) as caught:
                    self.provider.answer("Question", [], "answer-fixture")
                self.assertEqual(caught.exception.reason, "invalid_response")
                self.assertIsNone(caught.exception.__context__)

        self.client.responses.create.return_value = text_response("line one\nline two")
        with self.assertRaisesRegex(OpenAIProviderError, "^invalid_response$"):
            self.provider.lexical_query("Question", "translation-fixture")

    def test_sdk_failures_expose_only_sanitized_reason_and_http_status(self):
        failures = (
            (RuntimeError("fixture private payload"), 401, "authentication"),
            (RuntimeError("fixture private payload"), 403, "permission_denied"),
            (RuntimeError("fixture private payload"), 429, "rate_limit"),
            (RuntimeError("fixture private payload"), 500, "request_failed"),
            (TimeoutError("fixture private payload"), None, "timeout"),
            (ConnectionError("fixture private payload"), None, "connection"),
        )
        for failure, status, reason in failures:
            with self.subTest(status=status, reason=reason):
                failure.status_code = status
                self.client.embeddings.create.side_effect = failure
                with self.assertRaises(OpenAIProviderError) as caught:
                    self.provider.embed(["first"], "embedding-fixture")
                self.assertEqual(caught.exception.reason, reason)
                self.assertEqual(caught.exception.status, status)
                self.assertEqual(str(caught.exception), reason)
                self.assertIsNone(caught.exception.__context__)
                self.assertIsNone(caught.exception.__cause__)
        self.assertEqual(self.provider.usage()["embedding_calls"], len(failures))
        self.assertEqual(self.provider.usage()["input_tokens"], 0)

    def test_usage_counters_are_per_model_and_concurrent_snapshots_are_independent(self):
        self.client.embeddings.create.return_value = embedding_response((0, [1.0]))
        self.client.responses.create.side_effect = [
            text_response("Hermes docs"),
            text_response('{"status":"insufficient","claims":[]}', input_tokens=50, output_tokens=10),
            text_response('{"status":"insufficient","decisions":[]}', input_tokens=80, output_tokens=12),
        ]
        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(lambda n: self.provider.embed([str(n)], "embedding-fixture"), range(16)))
        self.provider.lexical_query("Question", "answer-and-translation-fixture")
        draft = self.provider.answer("Question", [], "answer-and-translation-fixture")
        self.provider.review_answer("Question", [], draft, "answer-and-translation-fixture")
        usage = self.provider.usage()
        self.assertEqual(usage, {
            "embedding_calls": 16, "lexical_calls": 1, "answer_calls": 1, "verification_calls": 1,
            "input_tokens": 16 * 4 + 13 + 50 + 80, "output_tokens": 5 + 10 + 12,
            "by_model": {
                "embedding-fixture": {
                    "embedding_calls": 16, "lexical_calls": 0, "answer_calls": 0, "verification_calls": 0,
                    "input_tokens": 64, "output_tokens": 0,
                },
                "answer-and-translation-fixture": {
                    "embedding_calls": 0, "lexical_calls": 1, "answer_calls": 1, "verification_calls": 1,
                    "input_tokens": 143, "output_tokens": 27,
                },
            },
        })
        usage["by_model"]["embedding-fixture"]["embedding_calls"] = 0
        self.assertEqual(self.provider.usage()["by_model"]["embedding-fixture"]["embedding_calls"], 16)


if __name__ == "__main__":
    unittest.main()
