"""Read-only Hermes RAG for the isolated lesson 06 deployment."""

import json
import math
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.requests import ClientDisconnect

from knowledge_core.corpus_sources import CREDENTIAL, PRIVATE_REFERENCE
from knowledge_core.openai_provider import (
    _ANSWER_FORMAT,
    _ANSWER_INSTRUCTIONS,
    _LEXICAL_INSTRUCTIONS,
    _numbered_excerpts,
    evidence_blocks,
)
from knowledge_core.retrieval import BM25Index, fuse
from public_quota import reserve


EMBEDDING_MODEL = "text-embedding-3-small"
ANSWER_MODEL = "gpt-6-luna"
DIMENSIONS = 256
MAX_INPUT_TOKENS = 12_000
QUESTION_BYTES = 800
BODY_BYTES = 4096
SOURCE = re.compile(
    r"https://github\.com/NousResearch/hermes-agent/blob/[0-9a-f]{40}/"
    r"apps/docs/content/en/[a-zA-Z0-9_./-]+(?:#L[1-9][0-9]*-L[1-9][0-9]*)?"
)
LINK = re.compile(r"(?:https?://|www\.|file:[/\\])", re.I)
INSUFFICIENT = {
    "status": "insufficient",
    "answer": "В учебной базе Hermes Agent недостаточно сведений для ответа.",
    "sources": [],
}
NO_CACHE = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@lru_cache(maxsize=1)
def corpus():
    root = Path(__file__).resolve().parent / "data" / "educational"
    documents = {}
    for record in rows(root / "manifest.jsonl"):
        url = record["source_uri"]
        if (
            record["access_scope"] != "public"
            or record["license"] != "MIT"
            or not SOURCE.fullmatch(url)
            or ".." in url
        ):
            raise ValueError("invalid document")
        documents[record["document_id"]] = {
            key: record[key] for key in ("document_id", "title", "version", "source_uri")
        }
    chunks = {}
    for record in rows(root / "chunks.jsonl"):
        document = documents[record["document_id"]]
        if (
            record["source_uri"] != document["source_uri"]
            or record["version"] != document["version"]
            or not SOURCE.fullmatch(record["source_locator"])
            or not record["source_locator"].startswith(document["source_uri"] + "#L")
        ):
            raise ValueError("invalid chunk")
        chunks[record["chunk_id"]] = record
    if not documents or not 1 <= len(chunks) < 2048:
        raise ValueError("invalid corpus")
    return documents, chunks, BM25Index.from_chunks(chunks.values())


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate fields")
    return result


async def read_question(request):
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type != "application/json" or request.headers.get("content-encoding", "identity") != "identity":
        raise ValueError("invalid content type")
    body = bytearray()
    async for part in request.stream():
        if len(body) + len(part) > BODY_BYTES:
            raise ValueError("body too large")
        body.extend(part)
    payload = json.loads(body.decode("utf-8"), object_pairs_hook=unique_fields)
    if not isinstance(payload, dict) or set(payload) != {"question"} or not isinstance(payload["question"], str):
        raise ValueError("invalid payload")
    value = unicodedata.normalize("NFKC", payload["question"])
    if any(unicodedata.category(character).startswith("C") and character not in "\t\n\r" for character in value):
        raise ValueError("invalid character")
    question = " ".join(value.split())
    if (
        not 1 <= len(question.encode("utf-8")) <= QUESTION_BYTES
        or PRIVATE_REFERENCE.search(question)
        or CREDENTIAL.search(question)
    ):
        raise ValueError("invalid question")
    return question


async def post(client, path, payload):
    response = await client.post(path, json=payload)
    response.raise_for_status()
    return response.json()


async def generate(client, instructions, data, limit, text_format=None):
    fields = {
        "model": ANSWER_MODEL,
        "instructions": instructions,
        "input": json.dumps(data, ensure_ascii=False),
        "reasoning": {"effort": "none"},
        "truncation": "disabled",
    }
    if text_format is not None:
        fields["text"] = {"format": text_format}
    usage = await post(client, "responses/input_tokens", fields)
    count = usage["input_tokens"]
    if type(count) is not int or not 0 < count <= MAX_INPUT_TOKENS:
        raise ValueError("input token limit")
    result = await post(
        client,
        "responses",
        {**fields, "max_output_tokens": limit, "store": False, "service_tier": "default"},
    )
    if result["status"] != "completed":
        raise ValueError("generation incomplete")
    messages = [
        part["text"]
        for item in result["output"] if item["type"] == "message"
        for part in item["content"] if part["type"] == "output_text"
    ]
    if len(messages) != 1 or not isinstance(messages[0], str):
        raise ValueError("generation invalid")
    return messages[0]


def normalize_vector(vector):
    if not isinstance(vector, list) or len(vector) != DIMENSIONS or any(
        type(value) not in (float, int) or not math.isfinite(value) for value in vector
    ):
        raise ValueError("invalid vector")
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("invalid vector norm")
    return [value / norm for value in vector]


async def vector_hits(client, question, chunks):
    # Re-embed the small read-only corpus in one bounded call. No shared mutable index.
    inputs = [question, *(chunk["text"] for chunk in chunks.values())]
    result = await post(client, "embeddings", {
        "model": EMBEDDING_MODEL, "input": inputs, "dimensions": DIMENSIONS, "encoding_format": "float",
    })
    vectors = {}
    for row in result["data"]:
        index = row["index"]
        if type(index) is not int or index not in range(len(inputs)) or index in vectors:
            raise ValueError("invalid vector index")
        vectors[index] = normalize_vector(row["embedding"])
    if len(vectors) != len(inputs):
        raise ValueError("missing vector")
    ranking = sorted(
        ((math.fsum(a * b for a, b in zip(vectors[0], vectors[index])), chunk_id)
         for index, chunk_id in enumerate(chunks, start=1)),
        key=lambda pair: (-pair[0], pair[1]),
    )
    return [
        {"chunk_id": chunk_id, "score": score, "rank": rank}
        for rank, (score, chunk_id) in enumerate(ranking[:20], start=1)
    ]


def public_answer(result, context, documents):
    if not isinstance(result, dict):
        raise ValueError("invalid answer")
    claims = result.get("claims")
    if result.get("status") == "insufficient" and claims == []:
        return INSUFFICIENT
    if result.get("status") != "answered" or not isinstance(claims, list) or not 1 <= len(claims) <= 8:
        raise ValueError("invalid answer")
    known = {chunk["chunk_id"]: chunk for chunk in context}
    sources = {}
    statements = []
    for claim in claims:
        text, citations = claim["text"], claim["evidence"]
        if (
            not isinstance(text, str) or not 1 <= len(text.strip()) <= 1800
            or LINK.search(text) or PRIVATE_REFERENCE.search(text) or CREDENTIAL.search(text)
            or not isinstance(citations, list) or not 1 <= len(citations) <= 8
        ):
            raise ValueError("invalid claim")
        references = []
        for citation in citations:
            chunk = known[citation["chunk_id"]]
            block = citation["block"]
            if type(block) is not int or not 1 <= block <= len(evidence_blocks(chunk["text"])):
                raise ValueError("invalid citation")
            url = chunk["source_locator"]
            if url not in sources:
                sources[url] = (len(sources) + 1, {"title": documents[chunk["document_id"]]["title"], "url": url})
            references.append(sources[url][0])
        statements.append(f"{text.strip()} " + " ".join(f"[{n}]" for n in sorted(set(references))))
    return {"status": "answered", "answer": "\n\n".join(statements),
            "sources": [source for _, source in sources.values()]}


async def search(question, provider_key):
    documents, chunks, lexical = corpus()
    async with httpx.AsyncClient(
        base_url="https://api.openai.com/v1/",
        headers={"Authorization": f"Bearer {provider_key}"},
        timeout=24,
        trust_env=False,
        follow_redirects=False,
    ) as client:
        vectors = await vector_hits(client, question, chunks)
        lexical_query = question
        if any("\u0400" <= character <= "\u052f" for character in question):
            lexical_query = await generate(client, _LEXICAL_INSTRUCTIONS, {"question": question}, 120)
            if not 1 <= len(lexical_query) <= 800 or len(lexical_query.splitlines()) != 1:
                raise ValueError("invalid lexical query")
        terms = lexical.search(lexical_query)
        if not terms and vectors[0]["score"] < 0.20:
            return INSUFFICIENT
        choices = fuse(vectors, terms, chunks)
        context = [chunks[hit["chunk_id"]] for hit in choices]
        if not context:
            return INSUFFICIENT
        output = await generate(client, _ANSWER_INSTRUCTIONS, {
            "question": question, "excerpts": _numbered_excerpts(context),
        }, 1400, _ANSWER_FORMAT)
        return public_answer(json.loads(output), context, documents)


def unavailable():
    return JSONResponse({"error": "unavailable"}, status_code=503, headers=NO_CACHE)


def new_app():
    return FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)


async def documents():
    try:
        return JSONResponse({"documents": list(corpus()[0].values())}, headers=NO_CACHE)
    except (ValueError, OSError, KeyError, TypeError):
        return unavailable()


async def query(request: Request):
    try:
        question = await read_question(request)
    except (ValueError, RecursionError, ClientDisconnect):
        return JSONResponse({"error": "invalid_question"}, status_code=400, headers=NO_CACHE)

    provider_key = os.environ.get("LESSON06_OPENAI_API_KEY", "").strip()
    # A separately tested live race is required before enabling model requests.
    if not provider_key or os.environ.get("LESSON06_QUOTA_VERIFIED") != "yes":
        return unavailable()
    try:
        corpus()
        if not await reserve():
            return JSONResponse({"error": "quota"}, status_code=429, headers=NO_CACHE)
        return JSONResponse(await search(question, provider_key), headers=NO_CACHE)
    except (httpx.HTTPError, ValueError, KeyError, TypeError, OSError, OverflowError):
        return unavailable()
