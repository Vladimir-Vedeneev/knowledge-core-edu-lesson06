"""Capture the RAG-DESIGN baseline and extract a separate educational test profile."""

import argparse
import hashlib
import json
import re
import sqlite3
import stat
import tempfile
from collections import Counter
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from knowledge_core.corpus_sources import load_bundle
from knowledge_core.corpus_store import CorpusStore, DATABASE_PATH
from knowledge_core.indexes import INDEX_PATH, IndexManager
from knowledge_core.web import ModelSettings, SETTINGS_PATH
from scripts.prepare_corpus import CORPUS, safe_path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("reports/RAG-PERF-01")
ARCHIVE = "rag-design-checkpoint.zip"
MANIFEST = "CHECKPOINT_MANIFEST.json"
BASE_FILES = """
.env.example .gitignore AGENTS.md README.md DESIGN.md PRODUCT.md pyproject.toml uv.lock run-local.ps1
docs/02_SPECIFICATION.md docs/03_ARCHITECTURE_AND_KNOWLEDGE.md docs/04_ROADMAP.md docs/05_ORCHESTRATION.md
docs/RAG_DESIGN_DIRECTION.md docs/tasks/AUTO_RUN_RAG02_TO_VISUAL.md docs/tasks/RAG-DESIGN.md
reports/RAG-DESIGN/REPORT.md
frontend/index.html frontend/package.json frontend/package-lock.json frontend/tsconfig.json
frontend/src/admin.tsx frontend/src/api.ts frontend/src/chat.tsx frontend/src/icons.tsx
frontend/src/knowledge-map-scene.ts frontend/src/knowledge-map.css frontend/src/knowledge-map.tsx
frontend/src/main.tsx frontend/src/styles.css frontend/src/vite-env.d.ts frontend/dist/index.html
knowledge_core/__init__.py knowledge_core/corpus.py knowledge_core/corpus_sources.py knowledge_core/corpus_store.py
knowledge_core/indexes.py knowledge_core/knowledge_graph.py knowledge_core/openai_provider.py knowledge_core/rag.py
knowledge_core/rag_cli.py knowledge_core/retrieval.py knowledge_core/web.py
scripts/browser_acceptance.mjs scripts/prepare_corpus.py scripts/rag04_fixture.py scripts/rag_acceptance.py
tests/test_corpus_cli.py tests/test_corpus_sources.py tests/test_corpus_store.py tests/test_evaluation.py
tests/test_indexes.py tests/test_knowledge_graph.py tests/test_openai_provider.py tests/test_prepare_corpus.py
tests/test_public_corpus.py tests/test_rag.py tests/test_retrieval.py tests/test_web.py
evaluation/RAG-01/questions.jsonl evaluation/RAG-03/independent.jsonl
""".split()
DIST_ASSET = re.compile(r"(?:index|knowledge-map)-[\w-]+\.(?:css|js)")
GENERATION_ID = re.compile(r"[0-9a-f]{32}")
SEGMENT_ID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
SEGMENT_FILES = {"header.bin", "data_level0.bin", "length.bin", "link_lists.bin", "index_metadata.pickle"}
SECRET_TEXT = re.compile(r"\b(?:sk-(?:proj-|svcacct-)?[a-zA-Z0-9_-]{40,}|gh[pousr]_[a-zA-Z0-9]{36,}"
                         r"|github_pat_[a-zA-Z0-9_]{40,}|AKIA[A-Z0-9]{16})\b")


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def read(relative: Path) -> bytes:
    source = safe_path(ROOT, relative)
    if not stat.S_ISREG(source.lstat().st_mode):
        raise ValueError(f"Expected a regular checkpoint input: {relative.as_posix()}")
    return source.read_bytes()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def ensure_no_sidecars(relative: Path) -> None:
    for suffix in ("-journal", "-wal", "-shm"):
        if safe_path(ROOT, relative.with_name(relative.name + suffix)).exists():
            raise ValueError(f"SQLite has an active sidecar: {relative.as_posix()}")


@contextmanager
def read_locked_database(relative: Path):
    ensure_no_sidecars(relative)
    path = safe_path(ROOT, relative)
    with path.open("rb") as database:
        header = database.read(20)
    if header[:16] != b"SQLite format 3\0" or header[18:20] != b"\x01\x01":
        raise ValueError(f"Expected an SQLite rollback-journal database: {relative.as_posix()}")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("BEGIN")
        if connection.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError(f"SQLite quick_check failed: {relative.as_posix()}")
        yield connection
        ensure_no_sidecars(relative)


def approved_data() -> list[Path]:
    paths = [CORPUS / name for name in ("approved_bundles.json", "manifest.jsonl", "chunks.jsonl")]
    registry = json.loads(read(CORPUS / "approved_bundles.json"))
    expected = ("initial", "remote-config-v1-0-2")
    if set(registry["bundles"]) != set(expected):
        raise ValueError("The educational approval registry no longer matches the baseline")
    for identifier in expected:
        bundle = load_bundle(ROOT, identifier)
        base = CORPUS if identifier == "initial" else CORPUS / "imports" / identifier
        paths.extend((base / "sources.json", base / "raw/LICENSE"))
        paths.extend(base / document.metadata["raw_path"] for document in bundle.documents)
        if identifier == "initial":
            paths.extend(base / document.metadata["normalized_path"] for document in bundle.documents)
    return paths


def generation_paths(path: Path) -> list[Path]:
    chroma = path / "chroma"
    files = [path / "manifest.json", path / "bm25.json", chroma / "chroma.sqlite3"]
    for directory in safe_path(ROOT, chroma).iterdir():
        if directory.name in {"chroma.sqlite3", "chroma.sqlite3-journal", "chroma.sqlite3-wal", "chroma.sqlite3-shm"}:
            continue
        if not SEGMENT_ID.fullmatch(directory.name):
            raise ValueError("Unexpected member in the published Chroma index")
        segment = safe_path(ROOT, chroma / directory.name)
        for member in segment.iterdir():
            if member.name not in SEGMENT_FILES:
                raise ValueError("Unexpected file in the published Chroma index segment")
            files.append(chroma / directory.name / member.name)
    return files


def capture():
    assets = Path("frontend/dist/assets")
    dist = [assets / path.name for path in safe_path(ROOT, assets).iterdir()]
    if not dist or any(not DIST_ASSET.fullmatch(path.name) for path in dist):
        raise ValueError("Unexpected RAG-DESIGN build asset")
    selected = [Path(name) for name in BASE_FILES] + dist + approved_data()
    settings = safe_path(ROOT, SETTINGS_PATH)
    if settings.is_file():
        ModelSettings.model_validate(json.loads(read(SETTINGS_PATH))).models()
        selected.append(SETTINGS_PATH)

    with read_locked_database(DATABASE_PATH) as corpus:
        candidate, serving = CorpusStore(ROOT).serving_status()
        generation = serving["vector_generation_id"]
        if (candidate != serving or serving["index_status"] != "ready"
                or not isinstance(generation, str) or not GENERATION_ID.fullmatch(generation)
                or serving["bm25_generation_id"] != generation
                or corpus.execute("PRAGMA foreign_key_check").fetchone() is not None):
            raise ValueError("Expected one current, coherent, published retrieval snapshot")
        index = INDEX_PATH / generation
        database = index / "chroma/chroma.sqlite3"
        with read_locked_database(database):
            selected.extend([DATABASE_PATH, *generation_paths(index)])
            files = {path.as_posix(): read(path) for path in sorted(selected)}

    if len(files) != len(selected) or len(files) != len({name.casefold() for name in files}):
        raise ValueError("Duplicate checkpoint file names")
    if any(line.partition("=")[2].strip() for line in files[".env.example"].decode().splitlines()
           if line.strip() and not line.lstrip().startswith("#")):
        raise ValueError("The environment template contains a value")
    for name, payload in files.items():
        if not name.endswith((".sqlite3", ".bin", ".pickle")) and SECRET_TEXT.search(payload.decode("utf-8-sig")):
            raise ValueError(f"Credential-like text in {name}")
    metadata = json.loads(files[(index / "manifest.json").as_posix()])
    return files, serving, metadata


def verify_archive(archive: ZipFile) -> dict:
    manifest = json.loads(archive.read(MANIFEST))
    entries = set(manifest["sha256"])
    if archive.testzip() or len(archive.namelist()) != len(entries) + 1 or set(archive.namelist()) != entries | {MANIFEST}:
        raise ValueError("Checkpoint members or CRC do not match its manifest")
    if any(digest(archive.read(name)) != manifest["sha256"][name] for name in entries):
        raise ValueError("Checkpoint content does not match the SHA-256 manifest")
    return manifest


def checked_archive_path() -> Path:
    path = safe_path(ROOT, OUTPUT / ARCHIVE)
    recorded = read(OUTPUT / path.with_suffix(".sha256").name).decode("ascii").split()
    if recorded != [digest(path.read_bytes()), path.name]:
        raise ValueError("The checkpoint does not match the external SHA-256 digest")
    return path


def chroma_content(payload: bytes) -> tuple[list, dict]:
    with closing(sqlite3.connect(":memory:")) as database:
        database.deserialize(payload)
        schema = database.execute("SELECT type, name, tbl_name, sql FROM sqlite_schema ORDER BY name").fetchall()
        names = database.execute("SELECT name FROM sqlite_schema WHERE type = 'table'").fetchall()
        rows = {}
        for (table,) in names:
            if table != "acquire_write":
                identifier = '"' + table.replace('"', '""') + '"'
                rows[table] = Counter(database.execute(f"SELECT * FROM {identifier}"))
        return schema, rows


def compare_to_checkpoint() -> dict:
    with ZipFile(checked_archive_path()) as archive:
        manifest = verify_archive(archive)
        files, serving, index = capture()
        expected = manifest["sha256"]
        current = {name: digest(payload) for name, payload in files.items()}
        if set(expected) != set(current) or serving != manifest["serving"] or index != manifest["index"]:
            raise ValueError("The baseline inventory or published snapshot differs from the checkpoint")
        changed = [name for name in sorted(current) if current[name] != expected[name]]
        chroma = (INDEX_PATH / serving["vector_generation_id"] / "chroma/chroma.sqlite3").as_posix()
        if changed and (
            changed != [chroma] or chroma_content(archive.read(chroma)) != chroma_content(files[chroma])
        ):
            raise ValueError(f"Checkpoint baseline files changed: {', '.join(changed)}")
    return {
        "archive": ARCHIVE, "files_verified": len(files), "changed_byte_digests": changed,
        "chroma_check": "physical_bytes_match" if not changed else "schema_and_content_except_acquire_write_match",
        "snapshot_id": serving["snapshot_id"], "generation_id": serving["vector_generation_id"],
        "verdict": "PASS",
    }


def extract_profile(archive: ZipFile, manifest: dict, destination: Path) -> None:
    for name in manifest["sha256"]:
        path = Path(name)
        if not path.is_relative_to(CORPUS) and not path.is_relative_to(DATABASE_PATH.parent):
            continue
        target = safe_path(destination, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as output:
            output.write(archive.read(name))


def verify_recovery(archive: ZipFile, manifest: dict, directory: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="checkpoint-recovery-", dir=directory) as name:
        root = Path(name)
        extract_profile(archive, manifest, root)
        with IndexManager(root).open(manifest["index"]["embedding_model"]) as indexes:
            example = sorted(indexes.chunks_by_id)[0]
            vector = indexes._collection.get(ids=[example], include=["embeddings"])["embeddings"][0].tolist()
            vector_hits = indexes.vector_search(vector, top=3)
            lexical_hits = indexes.lexical_search("config", top=3)
            if not vector_hits or not lexical_hits:
                raise ValueError("Recovered profile did not return results in both channels")
            return {"vector_hits": len(vector_hits), "bm25_hits": len(lexical_hits)}


def create() -> None:
    directory = safe_path(ROOT, OUTPUT)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / ARCHIVE
    outputs = (target, target.with_suffix(".sha256"), directory / "CHECKPOINT_VERIFICATION.json")
    if any(path.exists() for path in outputs):
        raise FileExistsError("A checkpoint output already exists")
    files, serving, index = capture()
    manifest = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline": "RAG-DESIGN",
        "serving": serving,
        "index": index,
        "sha256": {name: digest(payload) for name, payload in files.items()},
    }
    with tempfile.TemporaryDirectory(prefix="checkpoint-stage-", dir=directory) as staging:
        temporary_zip = Path(staging) / ARCHIVE
        with ZipFile(temporary_zip, "x", ZIP_DEFLATED) as archive:
            for name, payload in files.items():
                archive.writestr(name, payload)
            archive.writestr(MANIFEST, json_bytes(manifest))
        with ZipFile(temporary_zip) as archive:
            verify_archive(archive)
            recovered = verify_recovery(archive, manifest, directory)
        current, current_serving, current_index = capture()
        if current_serving != serving or current_index != index or current != files:
            raise ValueError("The baseline changed during checkpoint verification")
        archive_digest = digest(temporary_zip.read_bytes())
        temporary_zip.rename(target)
    with outputs[1].open("x", encoding="ascii") as output:
        output.write(f"{archive_digest}  {target.name}\n")
    with outputs[2].open("xb") as output:
        output.write(json_bytes({
            "archive": target.name, "archive_sha256": archive_digest, "files_verified": len(files),
            "source_files_match": True, "zip_crc_and_members_match": True,
            "corpus_and_chroma_sqlite_quick_check": "ok", "embedding_model": index["embedding_model"],
            "storage_snapshot": serving, "index_manifest": index, "isolated_recovery": recovered,
            "settings_file_included": SETTINGS_PATH.as_posix() in files,
        }))
    print(f"Verified {len(files)} source files, archive SHA-256 {archive_digest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--verify", action="store_true", help="compare the project to the checkpoint")
    operation.add_argument("--extract-profile", type=Path, metavar="DESTINATION")
    options = parser.parse_args()
    if options.verify:
        print(json_bytes(compare_to_checkpoint()).decode("utf-8"), end="")
        return
    if options.extract_profile is None:
        create()
        return
    destination = safe_path(ROOT, options.extract_profile)
    with ZipFile(checked_archive_path()) as archive:
        manifest = verify_archive(archive)
        destination.mkdir(parents=True, exist_ok=False)
        extract_profile(archive, manifest, destination)
    print(f"Restored educational data and storage to {destination}")


if __name__ == "__main__":
    main()
