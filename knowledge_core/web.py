"""Local educational API and built React application."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

from knowledge_core.corpus_sources import BUNDLE_ID, ERROR_MESSAGES, CorpusSourceError, approved_bundle_ids, load_bundle
from knowledge_core.corpus_store import REJECTION_REASONS, CorpusStore, CorpusStoreError
from knowledge_core.indexes import INDEX_PATH, IndexUnavailable
from knowledge_core.knowledge_graph import knowledge_graph
from knowledge_core.openai_provider import OpenAIProvider, OpenAIProviderError
from knowledge_core.rag import DEFAULT_ANSWER_MODEL, DEFAULT_EMBEDDING_MODEL, InvalidQuestion, RagService, RagSettings
from scripts.prepare_corpus import DOCUMENT_ID, safe_path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = Path("storage/educational/web_settings.json")
ANSWER_MODELS = (DEFAULT_ANSWER_MODEL, "gpt-5.5", "gpt-4.1-mini")
EMBEDDING_MODELS = (DEFAULT_EMBEDDING_MODEL, "text-embedding-3-large")
_LOOPBACK_HOST = re.compile(r"(?:localhost|127\.0\.0\.1)(?::[0-9]{1,5})?", re.IGNORECASE | re.ASCII)
_GENERATION = re.compile(r"[0-9a-f]{32}")
_INDEX_ERRORS = frozenset({
    "embedding_invalid", "embedding_model_invalid", "index_changed", "index_corrupt", "index_empty",
    "index_model_mismatch", "index_pending", "index_unsafe_path", "index_write_failed", "vector_search_failed",
})
_PROVIDER_ERRORS = frozenset({
    "authentication", "connection", "invalid_response", "missing_api_key", "permission_denied",
    "rate_limit", "request_failed", "response_output_limit", "sdk_unavailable", "timeout",
})
_RAG_ERRORS = frozenset({
    "incomplete_verification", "invalid_answer", "invalid_verification", "search_channel_failed",
    "unconfirmed_citation", "verification_failed",
})
_PUBLIC_REASONS = _INDEX_ERRORS | _PROVIDER_ERRORS | _RAG_ERRORS | REJECTION_REASONS | ERROR_MESSAGES.keys()


class ApiError(Exception):
    def __init__(self, code: str, status: int, *, result: dict | None = None):
        self.code = code
        self.status = status
        self.result = result


def _reason(value: str) -> str:
    return value if value in _PUBLIC_REASONS else "operation_failed"


def _error_code(error: Exception) -> str:
    if isinstance(error, ApiError):
        return error.code
    if isinstance(error, InvalidQuestion):
        return "invalid_question"
    if isinstance(error, (CorpusSourceError, CorpusStoreError, IndexUnavailable, OpenAIProviderError)):
        return _reason(error.reason)
    if isinstance(error, (OSError, sqlite3.Error)):
        return "storage_error"
    return "operation_failed"


def _error_status(code: str) -> int:
    if code == "invalid_question":
        return 422
    if code in {"index_empty", "index_pending", "index_model_mismatch", "index_changed"}:
        return 409
    if code == "timeout":
        return 504
    if code in {"missing_api_key", "sdk_unavailable", "rate_limit"}:
        return 503
    if code in _PROVIDER_ERRORS | _RAG_ERRORS | {"embedding_invalid", "vector_search_failed"}:
        return 502
    return 500


class EmptyBody(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Question(EmptyBody):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class CorpusChange(EmptyBody):
    action: Literal["import", "replace", "deactivate"]
    bundle_id: Annotated[str, StringConstraints(pattern=f"^{BUNDLE_ID.pattern}$", max_length=64)] | None = None
    document_id: Annotated[str, StringConstraints(pattern=f"^{DOCUMENT_ID.pattern}$", max_length=128)] | None = None

    @model_validator(mode="after")
    def identifiers_match_action(self):
        needs_bundle = self.action != "deactivate"
        needs_document = self.action != "import"
        if (self.bundle_id is not None) != needs_bundle or (self.document_id is not None) != needs_document:
            raise ValueError("Incorrect identifiers for this corpus action")
        return self


class ModelSettings(EmptyBody):
    answer_model: Annotated[str, StringConstraints(max_length=101)]
    embedding_model: Annotated[str, StringConstraints(max_length=101)]

    def models(self) -> RagSettings:
        if self.answer_model not in ANSWER_MODELS or self.embedding_model not in EMBEDDING_MODELS:
            raise ApiError("unsupported_model", 422)
        return RagSettings(answer_model=self.answer_model, embedding_model=self.embedding_model)


def _as_models(settings: RagSettings) -> dict:
    return {"answer_model": settings.answer_model, "embedding_model": settings.embedding_model}


def _safe_absolute(path: Path) -> Path:
    path = path.absolute()
    return safe_path(Path(path.anchor), path.relative_to(path.anchor))


def _read_object(path: Path) -> dict:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("Expected a regular file")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected an object")
    return value


class SettingsStore:
    def __init__(self, root: Path):
        self.root = root

    def load(self, serving: dict) -> RagSettings:
        try:
            path = _safe_absolute(self.root / SETTINGS_PATH)
            try:
                state = _read_object(path)
            except FileNotFoundError:
                return RagSettings()
            return self._effective(state, serving)
        except (OSError, ValueError, TypeError, KeyError, RecursionError):
            raise ApiError("settings_invalid", 500) from None

    def _effective(self, state: dict, serving: dict) -> RagSettings:
        if set(state) - {"current", "pending", "previous_generation_id"}:
            raise ValueError("Invalid settings fields")
        current = ModelSettings.model_validate(state["current"]).models()
        if "pending" not in state:
            return current
        pending = ModelSettings.model_validate(state["pending"]).models()
        generation = serving["vector_generation_id"]
        if generation is None or generation == state["previous_generation_id"]:
            return current
        if not _GENERATION.fullmatch(generation):
            raise ValueError("Invalid generation ID")
        manifest = _read_object(_safe_absolute(self.root / INDEX_PATH / generation / "manifest.json"))
        if manifest["generation_id"] != generation or manifest["snapshot_id"] != serving["snapshot_id"]:
            raise ValueError("Invalid serving manifest")
        return pending if manifest["embedding_model"] == pending.embedding_model else current

    def save(self, current: RagSettings, *, pending: RagSettings | None = None, serving: dict | None = None) -> None:
        state = {"current": _as_models(current)}
        if pending is not None:
            state.update(pending=_as_models(pending), previous_generation_id=serving["vector_generation_id"])
        temporary = None
        try:
            path = _safe_absolute(self.root / SETTINGS_PATH)
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
                temporary = Path(output.name)
                json.dump(state, output, indent=2)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            temporary.replace(path)
        except (OSError, ValueError):
            raise ApiError("settings_write_failed", 500) from None
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink(missing_ok=True)


class Jobs:
    def __init__(self, executor: ThreadPoolExecutor, operation_lock: Lock):
        self._executor = executor
        self._operation_lock = operation_lock
        self._lock = Lock()
        self._jobs: dict[str, dict] = {}

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.copy() if job else None

    def latest(self) -> dict | None:
        with self._lock:
            return self._latest()

    def _latest(self) -> dict | None:
        identifier = next(reversed(self._jobs), None)
        return self._jobs[identifier].copy() if identifier is not None else None

    def require_idle(self) -> None:
        with self._lock:
            self._check_idle()

    def _check_idle(self) -> None:
        latest = self._latest()
        if latest and latest["state"] in {"queued", "running"}:
            raise ApiError("job_in_progress", 409)

    def enqueue(self, kind: str, operation: Callable[[Callable[[str], None]], dict]) -> dict:
        with self._lock:
            self._check_idle()
            identifier = uuid4().hex
            job = {"id": identifier, "kind": kind, "state": "queued", "phase": "queued"}
            self._jobs[identifier] = job
            while len(self._jobs) > 32:
                del self._jobs[next(iter(self._jobs))]
            self._executor.submit(self._run, identifier, operation)
            return job.copy()

    def _update(self, identifier: str, **fields) -> None:
        with self._lock:
            self._jobs[identifier].update(fields)

    def _run(self, identifier: str, operation: Callable[[Callable[[str], None]], dict]) -> None:
        def phase(value: str) -> None:
            self._update(identifier, phase=value)

        with self._operation_lock:
            self._update(identifier, state="running", phase="preparing")
            try:
                result = operation(phase)
            except Exception as error:
                failure = {"state": "failed", "error": _error_code(error)}
                if isinstance(error, ApiError) and error.result is not None:
                    failure["result"] = error.result
                self._update(identifier, **failure)
            else:
                self._update(identifier, state="succeeded", phase="done", result=result)


def create_app(
    project_root: Path | None = None,
    frontend_path: Path | None = None,
    provider_factory: Callable[[], OpenAIProvider] = OpenAIProvider,
) -> FastAPI:
    root = (project_root if project_root is not None else PROJECT_ROOT).absolute()
    frontend = frontend_path if frontend_path is not None else root / "frontend" / "dist"
    store = CorpusStore(root)
    settings_store = SettingsStore(root)
    operation_lock = Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="knowledge-core-writer") as executor:
            app.state.jobs = Jobs(executor, operation_lock)
            yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def protect_local_requests(request: Request, call_next):
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        unsafe_method = request.method not in {"GET", "HEAD", "OPTIONS"}
        if not _LOOPBACK_HOST.fullmatch(host):
            return JSONResponse({"error": "invalid_host"}, status_code=400)
        if unsafe_method and (
            (origin is not None and origin.lower() != f"{request.url.scheme}://{host.lower()}")
            or request.headers.get("sec-fetch-site") == "cross-site"
        ):
            return JSONResponse({"error": "invalid_origin"}, status_code=403)
        try:
            response = await call_next(request)
        except ApiError as error:
            response = JSONResponse({"error": error.code}, status_code=error.status)
        except Exception as error:
            code = _error_code(error)
            response = JSONResponse({"error": code}, status_code=_error_status(code))
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        code = "invalid_question" if request.url.path == "/api/query" else "invalid_request"
        return JSONResponse({"error": code}, status_code=422)

    @contextmanager
    def exclusive_operation():
        if not operation_lock.acquire(blocking=False):
            raise ApiError("operation_in_progress", 409)
        try:
            yield
        finally:
            operation_lock.release()

    def current_settings() -> RagSettings:
        return settings_store.load(store.serving_status()[1])

    def service(settings: RagSettings) -> RagService:
        return RagService(root, provider=provider_factory(), settings=settings)

    def accepted(kind: str, operation) -> JSONResponse:
        job = app.state.jobs.enqueue(kind, operation)
        return JSONResponse({"job": job}, status_code=202)

    @app.get("/api/status")
    def status():
        corpus, serving = store.serving_status()
        return {
            "settings": _as_models(settings_store.load(serving)),
            "available_models": {"answer": ANSWER_MODELS, "embedding": EMBEDDING_MODELS},
            "corpus": corpus,
            "job": app.state.jobs.latest(),
            "key_configured": bool(os.environ.get("OPENAI_API_KEY", "").strip()),
        }

    @app.get("/api/documents")
    def documents():
        return {"documents": store.documents()}

    @app.get("/api/graph")
    def graph():
        return knowledge_graph(store)

    def check_document_id(document_id: str) -> None:
        if len(document_id) > 128 or not DOCUMENT_ID.fullmatch(document_id):
            raise ApiError("invalid_document_id", 422)

    @app.get("/api/documents/{document_id}/history")
    def history(document_id: str):
        check_document_id(document_id)
        return {"versions": store.history(document_id)}

    @app.get("/api/documents/{document_id}/chunks")
    def chunks(document_id: str):
        check_document_id(document_id)
        return {"chunks": [chunk for chunk in store.active_chunks() if chunk["document_id"] == document_id]}

    @app.get("/api/bundles")
    def bundles():
        return {"bundles": approved_bundle_ids(root)}

    @app.post("/api/query")
    def query(body: Question):
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if key and key in body.question:
            raise ApiError("invalid_question", 422)
        with exclusive_operation():
            rag = service(current_settings())
            result = rag.query(body.question)
            result["diagnostics"]["api_usage"] = rag.provider.usage()
        if result["status"] != "error":
            return result
        diagnostics = result["diagnostics"]
        for name in ("vector", "bm25", "verification"):
            for field in ("error", "translation_error"):
                if diagnostics[name].get(field):
                    diagnostics[name][field] = _reason(diagnostics[name][field])
        result["error"] = _reason(result["error"])
        return JSONResponse(result, status_code=_error_status(result["error"]))

    @app.post("/api/corpus", status_code=202)
    def change_corpus(body: CorpusChange):
        def change(phase):
            settings = current_settings()
            if body.action == "deactivate":
                phase("updating_corpus")
                updated = store.deactivate(body.document_id)
            else:
                phase("validating_bundle")
                try:
                    bundle = load_bundle(root, body.bundle_id)
                except CorpusSourceError as error:
                    store.record_rejection(body.action, error.reason)
                    raise
                phase("updating_corpus")
                updated = store.apply_bundle(bundle, replace_document_id=body.document_id)
            if updated["chunk_count"] == 0:
                return {"corpus": updated, "reindex_skipped": "empty_corpus"}
            if updated["outcome"] == "noop" and updated["index_status"] == "ready":
                return {"corpus": updated, "reindex_skipped": "unchanged_corpus"}
            phase("reindexing")
            try:
                return {"corpus": updated, "index": service(settings).reindex()}
            except Exception as error:
                code = _error_code(error)
                raise ApiError(code, _error_status(code), result={"corpus": updated}) from None

        return accepted(body.action, change)

    @app.post("/api/reindex", status_code=202)
    def reindex(body: EmptyBody):
        def rebuild(phase):
            phase("reindexing")
            if store.status()["chunk_count"] == 0:
                raise IndexUnavailable("index_empty")
            return {"index": service(current_settings()).reindex()}

        return accepted("reindex", rebuild)

    @app.put("/api/settings")
    def update_settings(body: ModelSettings):
        desired = body.models()
        with exclusive_operation():
            app.state.jobs.require_idle()
            current = current_settings()
            if desired.embedding_model == current.embedding_model:
                settings_store.save(desired)
                return {"job": None}

            def rebuild(phase):
                corpus, serving = store.serving_status()
                if corpus["chunk_count"] == 0:
                    settings_store.save(desired)
                    return {"settings": _as_models(desired), "reindex_skipped": "empty_corpus"}
                phase("reindexing")
                rag = service(desired)
                # Persist the intent before publishing the index. After a restart only a published
                # generation with the requested model can expose the pending pair of settings.
                settings_store.save(current, pending=desired, serving=serving)
                index = rag.reindex()
                return {"settings": _as_models(desired), "index": index}

            return accepted("settings", rebuild)

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        job = app.state.jobs.get(job_id)
        if job is None:
            raise ApiError("job_not_found", 404)
        return {"job": job}

    def frontend_file(relative: Path, *, missing: ApiError) -> FileResponse:
        try:
            path = _safe_absolute(frontend / relative)
            if path.is_file():
                return FileResponse(path)
        except (OSError, ValueError):
            pass
        raise missing

    @app.get("/", include_in_schema=False)
    def frontend_index():
        return frontend_file(Path("index.html"), missing=ApiError("frontend_not_built", 503))

    @app.get("/assets/{asset_path:path}", include_in_schema=False)
    def frontend_asset(asset_path: str):
        relative = Path(asset_path)
        if relative.anchor:
            raise ApiError("asset_not_found", 404)
        return frontend_file(Path("assets") / relative, missing=ApiError("asset_not_found", 404))

    return app
