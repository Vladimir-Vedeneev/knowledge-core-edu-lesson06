"""Run the local hybrid search and validate evidence in OpenAI answers."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from html import unescape
from pathlib import Path
import re
from time import perf_counter
from urllib.parse import unquote
from uuid import uuid4

from knowledge_core.corpus_sources import CREDENTIAL, PRIVATE_REFERENCE
from knowledge_core.indexes import IndexManager, IndexUnavailable
from knowledge_core.openai_provider import OpenAIProvider, OpenAIProviderError, REVIEW_REASONS, evidence_blocks
from knowledge_core.retrieval import fuse


DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_ANSWER_MODEL = "gpt-5.4"
LEXICAL_MODEL = "gpt-4.1-mini"
VERIFIER_MODEL = "gpt-5.5"
INSUFFICIENT = "В учебной базе Hermes Agent нет достаточного подтверждения для ответа на этот вопрос."
MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,100}")


class InvalidQuestion(ValueError):
    """A question that must not be sent to the provider."""


@dataclass(frozen=True)
class RagSettings:
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    answer_model: str = DEFAULT_ANSWER_MODEL
    channel_top: int = 20
    top: int = 8
    token_budget: int = 3200
    min_vector_without_bm25: float = 0.28

    def __post_init__(self):
        if not all(MODEL_NAME.fullmatch(name) for name in (self.embedding_model, self.answer_model)):
            raise ValueError("Invalid OpenAI model name.")
        if not 1 <= self.top <= self.channel_top <= 30 or not 1 <= self.token_budget <= 6000:
            raise ValueError("Invalid retrieval limits.")
        if not -1 <= self.min_vector_without_bm25 <= 1:
            raise ValueError("Invalid cosine threshold.")


def milliseconds(start: float) -> float:
    return round((perf_counter() - start) * 1000, 1)


def metadata(chunk: dict) -> dict:
    return {key: chunk[key] for key in ("chunk_id", "document_id", "section_path", "source_locator", "version")}


def verify_claims(payload: dict, context: list[dict]) -> list[dict]:
    if not isinstance(payload, dict) or payload.get("status") not in {"answered", "insufficient"}:
        raise ValueError("invalid_answer")
    claims = payload.get("claims")
    if not isinstance(claims, list) or len(claims) > 12:
        raise ValueError("invalid_answer")
    if payload["status"] == "insufficient" and not claims:
        return []
    if payload["status"] != "answered" or not claims:
        raise ValueError("invalid_answer")

    excerpts = {chunk["chunk_id"]: evidence_blocks(chunk["text"]) for chunk in context}
    verified = []
    for claim in claims:
        text = claim.get("text") if isinstance(claim, dict) else None
        evidence = claim.get("evidence") if isinstance(claim, dict) else None
        if not isinstance(text, str) or not text.strip() or not isinstance(evidence, list) or not evidence:
            raise ValueError("invalid_answer")
        confirmed = {}
        for citation in evidence:
            chunk_id = citation.get("chunk_id") if isinstance(citation, dict) else None
            block = citation.get("block") if isinstance(citation, dict) else None
            if not isinstance(chunk_id, str) or chunk_id not in excerpts or type(block) is not int:
                raise ValueError("unconfirmed_citation")
            if not 1 <= block <= len(excerpts[chunk_id]):
                raise ValueError("unconfirmed_citation")
            confirmed[chunk_id, block] = {"chunk_id": chunk_id, "block": block,
                                          "quotation": excerpts[chunk_id][block - 1]}
        verified.append({"text": text, "evidence": list(confirmed.values())})
    return verified


def apply_semantic_review(draft: list[dict], review: dict, context: list[dict]) -> tuple[list[dict], list[dict]]:
    if not isinstance(review, dict) or review.get("status") not in {"answered", "insufficient"}:
        raise ValueError("invalid_verification")
    decisions = review.get("decisions")
    if not isinstance(decisions, list) or len(decisions) != len(draft):
        raise ValueError("incomplete_verification")

    audited = {}
    for row in decisions:
        if not isinstance(row, dict):
            raise ValueError("invalid_verification")
        claim_id, action, reason = row.get("claim_id"), row.get("action"), row.get("reason")
        replacement = row.get("replacement")
        if type(claim_id) is not int or not 1 <= claim_id <= len(draft) or claim_id in audited:
            raise ValueError("incomplete_verification")
        if (not isinstance(action, str) or action not in {"keep", "revise", "drop"}
                or not isinstance(reason, str) or reason not in REVIEW_REASONS):
            raise ValueError("invalid_verification")
        if (action == "revise") != isinstance(replacement, dict) or (action != "revise" and replacement is not None):
            raise ValueError("invalid_verification")
        if action == "keep" and reason != "supported":
            raise ValueError("invalid_verification")
        claim = replacement
        if action == "keep":
            claim = draft[claim_id - 1]
        audited[claim_id] = ({"claim_id": claim_id, "action": action, "reason": reason}, claim)

    ordered = [audited[key] for key in sorted(audited)]
    trace = [decision for decision, _ in ordered]
    remaining = [claim for _, claim in ordered if claim is not None]
    if remaining:
        remaining = verify_claims({"status": "answered", "claims": remaining}, context)
    if review["status"] == "insufficient":
        return [], trace
    if not remaining:
        raise ValueError("invalid_verification")
    return remaining, trace


class RagService:
    def __init__(self, project_root: Path, *, provider=None, settings: RagSettings | None = None):
        self.settings = settings or RagSettings()
        self.provider = provider if provider is not None else OpenAIProvider()
        self.indexes = IndexManager(project_root)

    def reindex(self) -> dict:
        return self.indexes.build(self.settings.embedding_model, self.provider.embed)

    def query(self, question: str) -> dict:
        started = perf_counter()
        question = question.strip()
        if not question or len(question) > 2000:
            raise InvalidQuestion("Введите от 1 до 2000 символов.")
        if PRIVATE_REFERENCE.search(unquote(unescape(question))) or CREDENTIAL.search(question):
            raise InvalidQuestion("Запрос содержит признаки закрытого пути или учётных данных.")

        diagnostics = {
            "answer_model": self.settings.answer_model,
            "embedding_model": self.settings.embedding_model,
            "verification": {"state": "not_run"},
            "vector": {"state": "not_run", "hits": []},
            "bm25": {"state": "not_run", "hits": []},
            "final_context": [],
            "thresholds": {"min_vector_without_bm25": self.settings.min_vector_without_bm25},
        }
        result = {"request_id": uuid4().hex, "question": question, "status": "error",
                  "answer": "", "claims": [], "sources": [], "diagnostics": diagnostics}

        try:
            with self.indexes.open(self.settings.embedding_model) as indexes:
                self._query_indexed(indexes, result)
        except IndexUnavailable as error:
            result["error"] = error.reason
        diagnostics["elapsed_ms"] = milliseconds(started)
        return result

    def _query_indexed(self, indexes, result: dict) -> None:
        question, diagnostics = result["question"], result["diagnostics"]
        diagnostics["snapshot"] = dict(indexes.status)

        def vector_channel():
            then = perf_counter()
            try:
                [vector] = self.provider.embed([question], self.settings.embedding_model)
                hits = indexes.vector_search(vector, top=self.settings.channel_top)
                return {"state": "ok", "elapsed_ms": milliseconds(then), "hits": hits}
            except (OpenAIProviderError, IndexUnavailable) as error:
                return {"state": "error", "error": error.reason, "elapsed_ms": milliseconds(then), "hits": []}

        def bm25_channel():
            then = perf_counter()
            translation, translation_error = None, None
            if any(char.isalpha() and not char.isascii() for char in question):
                try:
                    translation = self.provider.lexical_query(question, LEXICAL_MODEL)
                except OpenAIProviderError as error:
                    translation_error = error.reason
            query = f"{question}\n{translation}" if translation else question
            info = {"query": query, "translation": translation, "translation_error": translation_error,
                    "translation_model": LEXICAL_MODEL if translation or translation_error else None}
            try:
                hits = indexes.lexical_search(query, top=self.settings.channel_top)
                return {**info, "state": "ok", "elapsed_ms": milliseconds(then), "hits": hits}
            except IndexUnavailable as error:
                return {**info, "state": "error", "error": error.reason, "elapsed_ms": milliseconds(then), "hits": []}

        with ThreadPoolExecutor(max_workers=2) as executor:
            vector = executor.submit(vector_channel)
            bm25 = executor.submit(bm25_channel)
            diagnostics["vector"] = vector.result()
            diagnostics["bm25"] = bm25.result()

        vector_hits, bm25_hits = diagnostics["vector"]["hits"], diagnostics["bm25"]["hits"]
        for channel in (vector_hits, bm25_hits):
            for hit in channel:
                hit.update(metadata(indexes.chunks_by_id[hit["chunk_id"]]))
        if any(diagnostics[name]["state"] != "ok" for name in ("vector", "bm25")):
            result["error"] = "search_channel_failed"
            return

        ranking = fuse(vector_hits, bm25_hits, indexes.chunks_by_id, top=self.settings.top,
                       token_budget=self.settings.token_budget)
        for ranked in ranking:
            chunk = indexes.chunks_by_id[ranked["chunk_id"]]
            diagnostics["final_context"].append({**ranked, **metadata(chunk), "text": chunk["text"]})
        best_vector = max((hit["score"] for hit in vector_hits), default=-1.0)
        diagnostics["best_vector_similarity"] = best_vector
        if not ranking or (not bm25_hits and best_vector < self.settings.min_vector_without_bm25):
            result.update(status="insufficient", answer=INSUFFICIENT)
            diagnostics["reason"] = "retrieval_floor"
            return

        context = diagnostics["final_context"]
        then = perf_counter()
        try:
            generated = self.provider.answer(question, context, self.settings.answer_model)
            draft = verify_claims(generated, context)
        except OpenAIProviderError as error:
            result["error"] = error.reason
        except ValueError as error:
            result["error"] = str(error)
        diagnostics["generation_ms"] = milliseconds(then)
        if result.get("error"):
            return

        then = perf_counter()
        model = self.settings.answer_model
        verifier = DEFAULT_ANSWER_MODEL if model == VERIFIER_MODEL or model.startswith(VERIFIER_MODEL + "-") else VERIFIER_MODEL
        check = {"state": "error", "model": verifier, "draft_claims": len(draft)}
        diagnostics["verification"] = check
        try:
            review = self.provider.review_answer(question, context, generated, verifier)
            claims, decisions = apply_semantic_review(draft, review, context)
        except OpenAIProviderError as error:
            result["error"] = "verification_failed"
            check["error"] = error.reason
        except ValueError as error:
            result["error"] = "verification_failed"
            check["error"] = str(error)
        else:
            check.update(state="ok", verdict=review["status"], decisions=decisions, final_claims=len(claims))
            if not claims:
                result.update(status="insufficient", answer=INSUFFICIENT)
                diagnostics["reason"] = "verification_insufficient" if draft else "context_insufficient"
            else:
                cited = {citation["chunk_id"] for claim in claims for citation in claim["evidence"]}
                result.update(status="answered", claims=claims,
                              answer="\n\n".join(claim["text"] for claim in claims),
                              sources=[metadata(chunk) for chunk in context if chunk["chunk_id"] in cited])
        check["elapsed_ms"] = milliseconds(then)
