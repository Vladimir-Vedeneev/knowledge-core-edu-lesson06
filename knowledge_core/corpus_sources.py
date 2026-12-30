"""Read and verify explicitly approved local Hermes documentation bundles."""

import json
import re
from dataclasses import dataclass
from html import unescape
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

from scripts.prepare_corpus import (
    CORPUS,
    DOCS_BASE,
    LICENSE_PATH,
    REPOSITORY,
    WINDOWS_DEVICE,
    git_blob_sha,
    render_outputs,
    safe_path,
    sha256,
    validate_inventory,
)


REGISTRY = CORPUS / "approved_bundles.json"
BUNDLE_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
SHA256 = re.compile(r"[0-9a-f]{64}")
INVENTORY_FIELDS = {
    "repository", "tag", "commit", "retrieved_at", "license", "license_path",
    "license_blob_sha", "official_docs_base", "documents",
}
DOCUMENT_FIELDS = {"document_id", "title", "upstream_path", "raw_path", "blob_sha"}
PRIVATE_REFERENCE = re.compile(
    r"_private_corporate|(?:data|storage)[/\\]+corporate(?:[/\\]|$)|\bfile:[/\\]", re.I
)
CONTROL_CHARACTER = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
CREDENTIAL = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\b(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_\w{30,}|github_pat_\w{30,})"
    r"|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"
    r"|\bAIza[A-Za-z0-9_-]{35}\b"
    r"|\bxox[baprs]-[A-Za-z0-9-]{20,}"
    r"|\b[0-9]{7,12}:[A-Za-z0-9_-]{30,}"
    r"|\beyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{27,}"
    r"|\b(?:(?:[A-Z0-9_]+_)?(?:api[_ -]?key(?:_[0-9]+)?|token|password|secret)"
    r"[\"']?[ \t]*[:=][ \t]*[\"']?|authorization[\"']?[ \t]*:[ \t]*[\"']?bearer[ \t]+)"
    r"(?P<value>[A-Za-z0-9._/+\-=]{12,})",
    re.I,
)
PLACEHOLDERS = {
    "sk-or-v1-xxxxxxxxxxxx", "sk-or-v1-your-second-key", "sk-ant-api03-your-second-key",
    "sk-ant-api03-...", "sk-together-second-key", "your-api-key", "your_api_key", "your-token", "your_token",
    "your-password", "your_password", "your-secret", "your_secret", "xxxxxxxxxxxx",
}
ERROR_MESSAGES = {
    "invalid_bundle_id": "Expected a valid educational bundle ID.",
    "invalid_registry": "The educational bundle approval registry is invalid.",
    "unapproved_bundle": "The educational bundle is not approved.",
    "invalid_inventory": "The approved bundle inventory is invalid.",
    "unsafe_path": "An educational source path is forbidden.",
    "invalid_source": "The bundle must use official public Hermes documentation and its MIT license.",
    "checksum_mismatch": "Approved source checksums do not match.",
    "prohibited_content": "The approved source contains prohibited data.",
    "invalid_markdown": "The approved Markdown or MDX source is malformed or missing.",
    "invalid_artifacts": "The stored RAG-01 artifacts differ from reproducible outputs.",
}


class CorpusSourceError(ValueError):
    """Validation error safe for the local API, CLI and audit journal."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(ERROR_MESSAGES[reason])


@dataclass(frozen=True)
class DocumentInput:
    metadata: dict
    raw: bytes
    normalized: bytes
    chunks: tuple[dict, ...]


@dataclass(frozen=True)
class Bundle:
    bundle_id: str
    license_bytes: bytes
    documents: tuple[DocumentInput, ...]


def _valid_bundle_id(value: object) -> bool:
    return (
        isinstance(value, str) and len(value) <= 64 and BUNDLE_ID.fullmatch(value) is not None
        and WINDOWS_DEVICE.fullmatch(value) is None
    )


def _valid_sha256(value: object) -> bool:
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def _read(root: Path, relative: Path, missing: str) -> bytes:
    try:
        path = safe_path(root, relative)
    except (OSError, ValueError):
        raise CorpusSourceError("unsafe_path") from None
    try:
        if path.is_file():
            return path.read_bytes()
    except OSError:
        pass
    raise CorpusSourceError(missing)


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON property")
    return result


def _json_object(content: bytes, reason: str) -> dict:
    try:
        value = json.loads(content.decode("utf-8-sig"), object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        raise CorpusSourceError(reason) from None
    if not isinstance(value, dict):
        raise CorpusSourceError(reason)
    return value


def _approved_entries(root: Path) -> dict:
    data = _json_object(_read(root, REGISTRY, "invalid_registry"), "invalid_registry")
    entries = data.get("bundles")
    if (
        set(data) != {"schema", "bundles"} or type(data["schema"]) is not int
        or data["schema"] != 1 or not isinstance(entries, dict)
    ):
        raise CorpusSourceError("invalid_registry")
    for key, entry in entries.items():
        if (
            not _valid_bundle_id(key) or not isinstance(entry, dict)
            or set(entry) != {"inventory_sha256"} or not _valid_sha256(entry["inventory_sha256"])
        ):
            raise CorpusSourceError("invalid_registry")
    return entries


def _educational_root(project_root: Path) -> Path:
    root = project_root.absolute()
    try:
        return safe_path(Path(root.anchor), root.relative_to(root.anchor))
    except (OSError, ValueError):
        raise CorpusSourceError("unsafe_path") from None


def approved_bundle_ids(project_root: Path) -> list[str]:
    """List IDs from the validated approval registry without discovering other files."""
    return sorted(_approved_entries(_educational_root(project_root)))


def _scan_text(text: str, format_error: str) -> None:
    if CONTROL_CHARACTER.search(text) or not text.strip():
        raise CorpusSourceError(format_error)
    if PRIVATE_REFERENCE.search(unquote(unescape(text))):
        raise CorpusSourceError("prohibited_content")
    for match in CREDENTIAL.finditer(text):
        if (match["value"] or match[0]).casefold() not in PLACEHOLDERS:
            raise CorpusSourceError("prohibited_content")


def _source_text(content: bytes, format_error: str) -> str:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise CorpusSourceError(format_error) from None
    _scan_text(text, format_error)
    return text


def _validated_inventory(content: bytes, initial: bool) -> tuple[dict, list[dict]]:
    inventory = _json_object(content, "invalid_inventory")
    if (
        inventory.get("repository") != REPOSITORY or inventory.get("official_docs_base") != DOCS_BASE
        or inventory.get("license") != "MIT"
    ):
        raise CorpusSourceError("invalid_source")
    if inventory.get("license_path") != LICENSE_PATH:
        raise CorpusSourceError("unsafe_path")
    try:
        inventory, documents = validate_inventory(inventory)
    except ValueError:
        raise CorpusSourceError("invalid_inventory") from None

    inventory_fields = INVENTORY_FIELDS if initial else INVENTORY_FIELDS | {"license_sha256"}
    document_fields = DOCUMENT_FIELDS if initial else DOCUMENT_FIELDS | {"raw_sha256"}
    if set(inventory) != inventory_fields or (not initial and not _valid_sha256(inventory["license_sha256"])):
        raise CorpusSourceError("invalid_inventory")
    for document in documents:
        if set(document) != document_fields or (not initial and not _valid_sha256(document["raw_sha256"])):
            raise CorpusSourceError("invalid_inventory")
        raw_path = PurePosixPath(document["raw_path"])
        if (
            len(raw_path.parts) != 2 or WINDOWS_DEVICE.fullmatch(raw_path.name)
            or WINDOWS_DEVICE.fullmatch(document["document_id"])
            or raw_path.suffix != PurePosixPath(document["upstream_path"]).suffix
        ):
            raise CorpusSourceError("unsafe_path")
        title = document["title"]
        try:
            title.encode("utf-8")
        except UnicodeEncodeError:
            raise CorpusSourceError("invalid_inventory") from None
        _scan_text(title, "invalid_inventory")
    return inventory, documents


def _verify_checksums(content: bytes, expected_blob: str, expected_sha256: str | None) -> None:
    if git_blob_sha(content) != expected_blob or (
        expected_sha256 is not None and sha256(content) != expected_sha256
    ):
        raise CorpusSourceError("checksum_mismatch")


def load_bundle(project_root: Path, bundle_id: str) -> Bundle:
    """Validate one approved bundle without writing or discovering source files."""
    if not _valid_bundle_id(bundle_id):
        raise CorpusSourceError("invalid_bundle_id")
    root = _educational_root(project_root)
    entries = _approved_entries(root)
    if bundle_id not in entries:
        raise CorpusSourceError("unapproved_bundle")
    expected_inventory_hash = entries[bundle_id]["inventory_sha256"]
    initial = bundle_id == "initial"
    corpus = CORPUS if initial else CORPUS / "imports" / bundle_id
    content = _read(root, corpus / "sources.json", "invalid_inventory")
    if sha256(content) != expected_inventory_hash:
        raise CorpusSourceError("checksum_mismatch")
    inventory, documents = _validated_inventory(content, initial)

    license_bytes = _read(root, corpus / LICENSE_PATH, "invalid_source")
    _verify_checksums(license_bytes, inventory["license_blob_sha"], inventory.get("license_sha256"))
    license_text = _source_text(license_bytes, "invalid_source")
    if not license_text.startswith("MIT License") or not all(
        marker in license_text for marker in ("Permission is hereby granted", 'THE SOFTWARE IS PROVIDED "AS IS"')
    ):
        raise CorpusSourceError("invalid_source")

    raw_documents = {}

    def read_raw(document: dict) -> bytes:
        raw = _read(root, corpus / document["raw_path"], "invalid_markdown")
        _verify_checksums(raw, document["blob_sha"], document.get("raw_sha256"))
        _source_text(raw, "invalid_markdown")
        raw_documents[document["document_id"]] = raw
        return raw

    try:
        outputs = render_outputs(corpus, inventory, documents, read_raw)
    except CorpusSourceError:
        raise
    except ValueError:
        raise CorpusSourceError("invalid_markdown") from None

    if initial:
        for relative, output in outputs.items():
            if _read(root, relative, "invalid_artifacts") != output:
                raise CorpusSourceError("invalid_artifacts")

    chunks_by_document = {document["document_id"]: [] for document in documents}
    for line in outputs[corpus / "chunks.jsonl"].splitlines():
        chunk = json.loads(line)
        chunks_by_document[chunk["document_id"]].append(chunk)

    imported = []
    for line in outputs[corpus / "manifest.jsonl"].splitlines():
        metadata = json.loads(line)
        document_id = metadata["document_id"]
        imported.append(DocumentInput(
            metadata=metadata,
            raw=raw_documents[document_id],
            normalized=outputs[corpus / metadata["normalized_path"]],
            chunks=tuple(chunks_by_document[document_id]),
        ))
    return Bundle(bundle_id, license_bytes, tuple(imported))
