"""Build and open matching local vector and lexical generations for one corpus snapshot."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import struct
from array import array
from collections.abc import Callable, Iterator
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from uuid import uuid4

import chromadb
from chromadb.config import Settings
from chromadb.errors import ChromaError

from knowledge_core.corpus_store import CorpusStore, CorpusStoreError
from knowledge_core.retrieval import BM25Index
from scripts.prepare_corpus import safe_path


INDEX_PATH = Path("storage/educational/indexes")
_COLLECTION = "educational_chunks"
_BATCH_SIZE = 64
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_GENERATION = re.compile(r"[0-9a-f]{32}")
_SEGMENT = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_CHROMA_DATABASE = "chroma.sqlite3"
_DATABASE_FILES = {_CHROMA_DATABASE + suffix for suffix in ("", "-journal", "-wal", "-shm")}
_CHROMA_ERRORS = (ChromaError, ValueError, RuntimeError, OSError)
_Embedding = Callable[[list[str], str], list[list[float]]]


class IndexUnavailable(ValueError):
    """A failure with a machine-readable reason safe to surface in diagnostics."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _check_model(model: str) -> None:
    if not isinstance(model, str) or not _MODEL.fullmatch(model):
        raise IndexUnavailable("embedding_model_invalid")


def _normalized_vector(vector: list[float], dimension: int | None = None) -> list[float]:
    if not isinstance(vector, list) or not vector or (dimension is not None and len(vector) != dimension):
        raise IndexUnavailable("embedding_invalid")
    try:
        if any(type(value) not in (float, int) or not math.isfinite(value) for value in vector):
            raise IndexUnavailable("embedding_invalid")
    except OverflowError:
        raise IndexUnavailable("embedding_invalid") from None
    scale = max(abs(value) for value in vector)
    if scale == 0:
        raise IndexUnavailable("embedding_invalid")
    scaled = [value / scale for value in vector]
    norm = math.hypot(*scaled)
    return [value / norm for value in scaled]


def _json_bytes(value: dict) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _write_file(path: Path, content: bytes) -> None:
    with path.open("xb") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())


def _read_file(path: Path) -> bytes:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise IndexUnavailable("index_unsafe_path")
    return path.read_bytes()


def _client(path: Path):
    return chromadb.PersistentClient(path=path, settings=Settings(
        chroma_api_impl="chromadb.api.rust.RustBindingsAPI",
        anonymized_telemetry=False,
        chroma_otel_collection_endpoint="",
        chroma_otel_granularity=None,
    ))


def _digest_vector(digest, chunk_id: str, vector: list[float]) -> None:
    identifier = chunk_id.encode("utf-8")
    digest.update(struct.pack("<I", len(identifier)))
    digest.update(identifier)
    digest.update(struct.pack(f"<{len(vector)}f", *vector))


def _metadata(status: dict, generation_id: str, model: str, dimension: int) -> dict:
    return {
        "format_version": 1,
        "generation_id": generation_id,
        "snapshot_id": status["snapshot_id"],
        "fingerprint": status["fingerprint"],
        "chunk_count": status["chunk_count"],
        "embedding_model": model,
        "embedding_dimension": dimension,
        "vector_metric": "cosine",
    }


def _candidate_details(candidate: dict, serving: dict) -> dict:
    return {
        "candidate_snapshot_id": candidate["snapshot_id"],
        "candidate_index_status": candidate["index_status"],
        "corpus_update_pending": candidate["snapshot_id"] != serving["snapshot_id"],
    }


class ActiveIndexes:
    """An immutable generation view pinned to the corpus read by ``IndexManager.open``."""

    def __init__(self, status: dict, chunks_by_id: dict, client, collection, bm25: BM25Index):
        self.status = MappingProxyType(status)
        self.chunks_by_id = MappingProxyType(chunks_by_id)
        self._client = client
        self._collection = collection
        self._bm25 = bm25

    def __enter__(self) -> ActiveIndexes:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def vector_search(self, vector: list[float], top: int = 20) -> list[dict]:
        values = _normalized_vector(vector, self.status["embedding_dimension"])
        if top <= 0:
            return []
        limit = min(top, len(self.chunks_by_id))
        try:
            result = self._collection.query(query_embeddings=[values], n_results=limit, include=["distances"])
            distances = result["distances"][0]
            chunk_ids = result["ids"][0]
            if (len(distances) != limit or len(chunk_ids) != limit or len(set(chunk_ids)) != limit
                    or not set(chunk_ids) <= self.chunks_by_id.keys()
                    or any(not -1e-5 <= distance <= 2.0 + 1e-5 for distance in distances)):
                raise IndexUnavailable("index_corrupt")
        except IndexUnavailable:
            raise
        except (*_CHROMA_ERRORS, KeyError, IndexError, TypeError):
            raise IndexUnavailable("vector_search_failed") from None
        ranked = sorted(zip(chunk_ids, distances), key=lambda hit: (hit[1], hit[0]))
        return [
            {"chunk_id": chunk_id, "score": max(-1.0, min(1.0, 1.0 - distance)), "rank": rank}
            for rank, (chunk_id, distance) in enumerate(ranked, 1)
        ]

    def lexical_search(self, query: str, top: int = 20) -> list[dict]:
        return self._bm25.search(query, top=top)


class IndexManager:
    def __init__(self, project_root: Path):
        self._root = project_root.absolute()
        self._store = CorpusStore(self._root)

    def _path(self, relative: Path) -> Path:
        anchor = Path(self._root.anchor)
        try:
            return safe_path(anchor, self._root.relative_to(anchor) / INDEX_PATH / relative)
        except (OSError, ValueError):
            raise IndexUnavailable("index_unsafe_path") from None

    def _check_chroma_path(self, generation: Path) -> Path:
        chroma = self._path(generation / "chroma")
        if not self._path(generation / "chroma" / _CHROMA_DATABASE).is_file():
            raise IndexUnavailable("index_corrupt")
        for entry in chroma.iterdir():
            relative = generation / "chroma" / entry.name
            mode = self._path(relative).lstat().st_mode
            if entry.name in _DATABASE_FILES and stat.S_ISREG(mode):
                continue
            if not _SEGMENT.fullmatch(entry.name) or not stat.S_ISDIR(mode):
                raise IndexUnavailable("index_unsafe_path")
            for segment_file in entry.iterdir():
                if not stat.S_ISREG(self._path(relative / segment_file.name).lstat().st_mode):
                    raise IndexUnavailable("index_unsafe_path")
        return chroma

    def build(self, model: str, embed: _Embedding) -> dict:
        _check_model(model)
        status, chunks = self._corpus()
        generation_id = uuid4().hex
        generation = Path(generation_id)
        directory = self._path(generation)
        chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        batches = self._vector_batches(chunks_by_id, model, embed)
        first_ids, first_vectors = next(batches)
        metadata = _metadata(status, generation_id, model, len(first_vectors[0]))
        input_digest = hashlib.sha256()
        written_vectors = {}
        try:
            directory.mkdir(parents=True, exist_ok=False)
            client = _client(self._path(generation / "chroma"))
        except IndexUnavailable:
            raise
        except _CHROMA_ERRORS:
            raise IndexUnavailable("index_write_failed") from None
        with client:
            try:
                collection = client.create_collection(
                    _COLLECTION, metadata=metadata, embedding_function=None,
                    configuration={"hnsw": {"space": "cosine"}},
                )
            except _CHROMA_ERRORS:
                raise IndexUnavailable("index_write_failed") from None
            for ids, vectors in chain([(first_ids, first_vectors)], batches):
                for chunk_id, vector in zip(ids, vectors):
                    _digest_vector(input_digest, chunk_id, vector)
                    written_vectors[chunk_id] = array("f", vector)
                try:
                    collection.add(ids=ids, embeddings=vectors)
                except _CHROMA_ERRORS:
                    raise IndexUnavailable("index_write_failed") from None

        # Chroma's cosine index can renormalize its float32 vectors by a few ULPs.
        # Check their correspondence to the supplied vectors before sealing the digest of the persisted values.
        try:
            with _client(self._check_chroma_path(generation)) as reader:
                persisted = reader.get_collection(_COLLECTION, embedding_function=None)
                vector_digest = self._stored_digest(
                    persisted, sorted(chunks_by_id), metadata["embedding_dimension"], written_vectors,
                )
        except IndexUnavailable:
            raise
        except _CHROMA_ERRORS:
            raise IndexUnavailable("index_corrupt") from None
        bm25_bytes = _json_bytes(BM25Index.from_chunks(chunks).to_payload())
        try:
            _write_file(self._path(generation / "bm25.json"), bm25_bytes)
            _write_file(self._path(generation / "manifest.json"), _json_bytes({
                **metadata,
                "bm25_sha256": hashlib.sha256(bm25_bytes).hexdigest(),
                "input_vector_sha256": input_digest.hexdigest(),
                "vector_sha256": vector_digest,
            }))
        except OSError:
            raise IndexUnavailable("index_write_failed") from None

        # Validate from disk after Chroma has released the writer, before SQLite exposes either index.
        with self._load(status, chunks, model, generation_id) as candidate:
            candidate.vector_search(first_vectors[0], top=1)
        try:
            published = self._store.publish_index_generation(status, generation_id)
        except CorpusStoreError as error:
            raise IndexUnavailable(error.reason) from None
        return {**published, **metadata, **_candidate_details(published, published)}

    @staticmethod
    def _vector_batches(chunks_by_id: dict, model: str, embed: _Embedding) -> Iterator[tuple[list[str], list[list[float]]]]:
        identifiers = sorted(chunks_by_id)
        dimension = None
        for start in range(0, len(identifiers), _BATCH_SIZE):
            ids = identifiers[start:start + _BATCH_SIZE]
            embedded = embed([chunks_by_id[chunk_id]["text"] for chunk_id in ids], model)
            if not isinstance(embedded, list) or len(embedded) != len(ids):
                raise IndexUnavailable("embedding_invalid")
            vectors = []
            for vector in embedded:
                normalized = _normalized_vector(vector, dimension)
                dimension = len(normalized)
                vectors.append(normalized)
            yield ids, vectors

    def _corpus(self) -> tuple[dict, list[dict]]:
        try:
            status, chunks = self._store.active_corpus()
        except CorpusStoreError as error:
            raise IndexUnavailable(error.reason) from None
        if not chunks:
            raise IndexUnavailable("index_empty")
        if status["chunk_count"] != len(chunks) or len({chunk["chunk_id"] for chunk in chunks}) != len(chunks):
            raise IndexUnavailable("index_corrupt")
        return status, chunks

    def open(self, model: str) -> ActiveIndexes:
        _check_model(model)
        try:
            candidate, serving, chunks = self._store.serving_corpus()
        except CorpusStoreError as error:
            raise IndexUnavailable(error.reason) from None
        if candidate["chunk_count"] == 0:
            raise IndexUnavailable("index_empty")
        candidate_ready = candidate["index_status"] == "ready" and candidate == serving
        candidate_pending = (candidate["index_status"] == "pending"
                             and candidate["vector_generation_id"] is None and candidate["bm25_generation_id"] is None)
        if not (candidate_ready or candidate_pending):
            raise IndexUnavailable("index_corrupt")
        if serving["snapshot_id"] is None:
            raise IndexUnavailable("index_pending")
        if serving["chunk_count"] != len(chunks) or len({chunk["chunk_id"] for chunk in chunks}) != len(chunks):
            raise IndexUnavailable("index_corrupt")
        active = self._load(serving, chunks, model, serving["vector_generation_id"],
                            _candidate_details(candidate, serving))
        try:
            if self._store.serving_status() != (candidate, serving):
                raise IndexUnavailable("index_changed")
        except (CorpusStoreError, IndexUnavailable) as error:
            active.close()
            raise IndexUnavailable(error.reason) from None
        return active

    def _load(
        self, status: dict, chunks: list[dict], model: str, generation_id: str, candidate_details: dict | None = None,
    ) -> ActiveIndexes:
        if not isinstance(generation_id, str) or not _GENERATION.fullmatch(generation_id):
            raise IndexUnavailable("index_unsafe_path")
        generation = Path(generation_id)
        chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        client = None
        try:
            manifest = json.loads(_read_file(self._path(generation / "manifest.json")))
            if not isinstance(manifest, dict):
                raise IndexUnavailable("index_corrupt")
            dimension = manifest.get("embedding_dimension")
            metadata = _metadata(status, generation_id, manifest.get("embedding_model"), dimension)
            if type(dimension) is not int or dimension <= 0 or any(
                manifest.get(key) != value for key, value in metadata.items()
            ):
                raise IndexUnavailable("index_corrupt")
            _check_model(metadata["embedding_model"])
            if metadata["embedding_model"] != model:
                raise IndexUnavailable("index_model_mismatch")
            bm25_bytes = _read_file(self._path(generation / "bm25.json"))
            if hashlib.sha256(bm25_bytes).hexdigest() != manifest.get("bm25_sha256"):
                raise IndexUnavailable("index_corrupt")
            payload = json.loads(bm25_bytes)
            bm25 = BM25Index.from_payload(payload)
            if payload["document_lengths"].keys() != chunks_by_id.keys():
                raise IndexUnavailable("index_corrupt")
            client = _client(self._check_chroma_path(generation))
            collection = client.get_collection(_COLLECTION, embedding_function=None)
            if (collection.metadata != metadata or collection.configuration["hnsw"]["space"] != "cosine"
                    or collection.count() != len(chunks_by_id)):
                raise IndexUnavailable("index_corrupt")
            if self._stored_digest(collection, sorted(chunks_by_id), dimension) != manifest.get("vector_sha256"):
                raise IndexUnavailable("index_corrupt")
        except (*_CHROMA_ERRORS, KeyError, TypeError, OverflowError, struct.error) as error:
            if client is not None:
                client.close()
            if isinstance(error, IndexUnavailable):
                raise
            raise IndexUnavailable("index_corrupt") from None
        return ActiveIndexes({**status, **metadata, **(candidate_details or {})}, chunks_by_id, client, collection, bm25)

    @staticmethod
    def _stored_digest(
        collection, identifiers: list[str], dimension: int, written_vectors: dict[str, array] | None = None,
    ) -> str:
        digest = hashlib.sha256()
        for start in range(0, len(identifiers), _BATCH_SIZE):
            ids = identifiers[start:start + _BATCH_SIZE]
            result = collection.get(ids=ids, include=["embeddings"])
            embeddings = result["embeddings"]
            if embeddings is None or len(result["ids"]) != len(ids) or set(result["ids"]) != set(ids):
                raise IndexUnavailable("index_corrupt")
            by_id = dict(zip(result["ids"], embeddings, strict=True))
            for chunk_id in ids:
                vector = by_id[chunk_id]
                if len(vector) != dimension or any(not math.isfinite(value) for value in vector):
                    raise IndexUnavailable("index_corrupt")
                if written_vectors is not None and any(
                    not math.isclose(value, written, rel_tol=1e-6)
                    for value, written in zip(vector, written_vectors[chunk_id], strict=True)
                ):
                    raise IndexUnavailable("index_corrupt")
                _digest_vector(digest, chunk_id, vector)
        return digest.hexdigest()
