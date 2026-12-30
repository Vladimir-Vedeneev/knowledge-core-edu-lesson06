"""Prepare the pinned RAG-01 Hermes documentation corpus offline."""

import argparse
import hashlib
import json
import re
import stat
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from urllib.parse import urljoin, urlsplit


CORPUS = Path("data/educational")
REPOSITORY = "NousResearch/hermes-agent"
DOCS_PREFIX = "apps/docs/content/en/"
DOCS_BASE = "https://hermesagent.com/docs/"
LICENSE_PATH = "raw/LICENSE"
MIN_TOKENS = 400
MAX_TOKENS = 700
BLOB_SHA = re.compile(r"[0-9a-f]{40}")
DOCUMENT_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
WINDOWS_DEVICE = re.compile(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\..*)?", re.I)
WINDOWS_SHORT_NAME = re.compile(r"[^.\\/]{1,6}~[0-9]+(?:\.[^.\\/]{1,3})?")
MARKDOWN_PATH = r"(?:[A-Za-z0-9][A-Za-z0-9_-]*/)*[A-Za-z0-9][A-Za-z0-9_-]*\.mdx?"
HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$")
FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
ADMONITION = re.compile(r"^[ \t]*(:{3,})(?:[A-Za-z][\w-]*(?:\[.*\])?)?\s*$")
HEADING_ANCHOR = re.compile(r"[ \t]+\[#[a-zA-Z0-9_-]+\]$")
LIST_ITEM = re.compile(r"^[ \t]*(?:[-*+]|[0-9]{1,9}[.)])[ \t]+\S")
INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`).*?(?<!`)\1(?!`)")
LINK_DESTINATION = re.compile(
    r"(?P<prefix>(?<!\\)\]\(|^ {0,3}\[[^\]\n]+\]:[ \t]+)"
    r"(?P<destination><[^<>\n]+>|[^\s()<>]+)(?=[ \t)]|$)"
)
VIDEO_EMBED = re.compile(
    r"<div\b[^>]*>\s*<iframe\b(?P<attributes>[^>]*)>\s*</iframe>\s*</div>",
    re.DOTALL,
)


@dataclass(frozen=True)
class Line:
    text: str
    start: int
    end: int
    protected: bool = False


@dataclass
class Section:
    path: list[str]
    heading_line: int | None
    lines: list[Line]


def safe_path(project_root: Path, relative: Path) -> Path:
    """Reject link or junction traversal before opening a corpus path."""
    if project_root.drive.startswith("\\\\") or relative.anchor or any(
        part.casefold() in {"..", "_private_corporate"}
        or part.endswith((" ", ".")) or ":" in part
        or WINDOWS_DEVICE.fullmatch(part) or WINDOWS_SHORT_NAME.fullmatch(part)
        for part in relative.parts
    ):
        raise ValueError("Path is outside the educational corpus")

    current = project_root
    for part in relative.parts:
        current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            continue
        reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        if stat.S_ISLNK(info.st_mode) or reparse:
            raise ValueError(f"Links and reparse points are forbidden: {relative.as_posix()}")
        if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
            raise ValueError(f"Hard-linked files are forbidden: {relative.as_posix()}")
    return current


def file_bytes(project_root: Path, relative: Path) -> bytes:
    path = safe_path(project_root, relative)
    if not path.is_file():
        raise ValueError(f"Expected a regular file: {relative.as_posix()}")
    return path.read_bytes()


def git_blob_sha(content: bytes) -> str:
    header = f"blob {len(content)}\0".encode("ascii")
    return hashlib.sha1(header + content, usedforsecurity=False).hexdigest()


def checked_blob(project_root: Path, relative: str, expected: str) -> bytes:
    content = file_bytes(project_root, CORPUS / relative)
    if git_blob_sha(content) != expected:
        raise ValueError(f"Git blob mismatch: {relative}")
    return content


def field(record: dict, name: str, pattern: str | re.Pattern | None = None) -> str:
    value = record.get(name)
    if not isinstance(value, str) or not value.strip() or (
        pattern is not None and not re.fullmatch(pattern, value)
    ):
        raise ValueError(f"Invalid or missing inventory field: {name}")
    return value


def read_inventory(project_root: Path) -> tuple[dict, list[dict]]:
    inventory = json.loads(file_bytes(project_root, CORPUS / "sources.json"))
    return validate_inventory(inventory)


def validate_inventory(inventory: object) -> tuple[dict, list[dict]]:
    if not isinstance(inventory, dict):
        raise ValueError("Expected an object in sources.json")
    for name, expected in (
        ("repository", REPOSITORY),
        ("official_docs_base", DOCS_BASE),
        ("license", "MIT"),
        ("license_path", LICENSE_PATH),
    ):
        if field(inventory, name) != expected:
            raise ValueError(f"Inventory field {name} must be {expected}")
    field(inventory, "tag", r"v[0-9][A-Za-z0-9._-]*")
    field(inventory, "commit", BLOB_SHA)
    retrieved_at = datetime.fromisoformat(field(inventory, "retrieved_at"))
    if retrieved_at.utcoffset() != timedelta(0):
        raise ValueError("retrieved_at must use UTC")
    field(inventory, "license_blob_sha", BLOB_SHA)

    documents = inventory.get("documents")
    if not isinstance(documents, list) or not documents:
        raise ValueError("Inventory must contain documents")
    seen = {name: set() for name in ("document_id", "upstream_path", "raw_path")}
    for document in documents:
        if not isinstance(document, dict):
            raise ValueError("Each document must be an object")
        field(document, "title")
        field(document, "blob_sha", BLOB_SHA)
        for name, pattern in (
            ("document_id", DOCUMENT_ID),
            ("upstream_path", re.escape(DOCS_PREFIX) + MARKDOWN_PATH),
            ("raw_path", r"raw/" + MARKDOWN_PATH),
        ):
            value = field(document, name, pattern).casefold()
            if value in seen[name]:
                raise ValueError(f"Duplicate document {name}: {value}")
            seen[name].add(value)
    return inventory, sorted(documents, key=lambda document: document["document_id"])


def rewrite_links(line: str, source_uri: str, upstream_path: str) -> str:
    docs_path = upstream_path.removeprefix(DOCS_PREFIX)
    page_uri = urljoin(DOCS_BASE, str(PurePosixPath(docs_path).with_suffix("")))

    def replace(match: re.Match) -> str:
        raw = match["destination"]
        bracketed = raw.startswith("<")
        dest = raw[1:-1] if bracketed else raw
        parts = urlsplit(dest)
        if parts.scheme or parts.netloc or dest.startswith(("#", "?")):
            return match[0]
        base = page_uri
        if not dest.startswith("/") and parts.path.lower().endswith((".md", ".mdx")):
            base = source_uri
        uri = urljoin(base, dest)
        return match["prefix"] + (f"<{uri}>" if bracketed else uri)

    # Inline code is literal. A link label may itself contain inline code.
    literal_ranges = [match.span() for match in INLINE_CODE.finditer(line)]
    return LINK_DESTINATION.sub(
        lambda match: match[0]
        if any(start <= match.start() < end for start, end in literal_ranges)
        else replace(match),
        line,
    )


def video_link(block: str) -> str:
    embed = VIDEO_EMBED.fullmatch(block)
    if not embed:
        raise ValueError("Unexpected content in the Quickstart MDX video wrapper")
    source = re.search(r'\bsrc="(https://[^"\s()]+)"', embed["attributes"])
    title = re.search(r'\btitle="([^"\r\n]+)"', embed["attributes"])
    if not source or not title:
        raise ValueError("Quickstart MDX video wrapper has no usable title or URL")
    label = title[1].replace("[", r"\[").replace("]", r"\]")
    return f"[{label}]({source[1]})"


def normalize(content: bytes, source_uri: str, upstream_path: str) -> list[Line]:
    raw = content.decode("utf-8-sig").replace("\r\n", "\n").split("\n")
    start = 0
    if raw[0] == "---":
        try:
            start = raw.index("---", 1) + 1
        except ValueError as error:
            raise ValueError(f"Unclosed front matter: {upstream_path}") from error

    lines = []
    fence = ""
    admonitions = []
    cursor = start
    while cursor < len(raw):
        first = cursor + 1
        line = raw[cursor]
        cursor += 1
        marker = FENCE.fullmatch(line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
            lines.append(Line(line, first, first, protected=True))
            continue
        if marker and (marker[1].startswith("~") or "`" not in marker[2]):
            fence = marker[1]
            lines.append(Line(line, first, first, protected=True))
            continue

        stripped = line.strip()
        if stripped.startswith("<!--") and stripped.endswith("-->"):
            continue
        if upstream_path.endswith("/windows-wsl-quickstart.md") and (
            stripped == ":::info[简体中文]"
            and cursor + 1 < len(raw)
            and "switch via the **language** menu" in raw[cursor]
            and raw[cursor + 1].strip() == ":::"
        ):
            cursor += 2
            continue
        if upstream_path.endswith("quickstart.mdx") and stripped.startswith("<div style="):
            closing = next((i for i in range(cursor, len(raw)) if raw[i].strip() == "</div>"), None)
            if closing is None:
                raise ValueError(f"Unclosed MDX video wrapper: {upstream_path}:{first}")
            link = video_link("\n".join(raw[cursor - 1 : closing + 1]))
            cursor = closing + 1
            lines.append(Line(link, first, cursor, protected=bool(admonitions)))
            continue

        directive = ADMONITION.fullmatch(line)
        protected = bool(admonitions) or bool(directive)
        if directive:
            if stripped == directive[1]:
                if not admonitions or len(directive[1]) < admonitions[-1]:
                    raise ValueError(f"Unexpected admonition closer: {upstream_path}:{first}")
                admonitions.pop()
            else:
                admonitions.append(len(directive[1]))

        text = rewrite_links(line, source_uri, upstream_path)
        lines.append(Line(text, first, first, protected))

    if fence or admonitions:
        raise ValueError(f"Unclosed code fence or admonition: {upstream_path}")
    if not any(line.text.strip() for line in lines):
        raise ValueError(f"Document has no normalized content: {upstream_path}")
    return lines


def sections(lines: list[Line], title: str) -> list[Section]:
    result = []
    ancestors = []
    current = Section([title], None, [])
    for line in lines:
        heading = None if line.protected else HEADING.fullmatch(line.text)
        if not heading:
            current.lines.append(line)
            continue
        if current.heading_line is not None or any(item.text.strip() for item in current.lines):
            result.append(current)
        level = len(heading[1])
        label = re.sub(r"[ \t]+#+$", "", heading[2]).strip()
        label = HEADING_ANCHOR.sub("", label)
        while ancestors and ancestors[-1][0] >= level:
            ancestors.pop()
        ancestors.append((level, label))
        current = Section([name for _, name in ancestors], line.start, [])
    result.append(current)
    return result


def semantic_blocks(lines: list[Line]) -> list[list[Line]]:
    """Split at blank lines while keeping lists and introductions with their blocks."""
    blocks = []
    block = []
    gap = []
    has_list = False
    for line in lines:
        if not line.text.strip() and not line.protected:
            if block:
                gap.append(line)
            continue
        list_item = bool(LIST_ITEM.match(line.text) and not line.protected)
        if gap:
            previous = block[-1]
            introduces_block = not previous.protected and previous.text.rstrip().endswith(":")
            continuation = introduces_block or (
                has_list and (list_item or line.text.startswith(("  ", "\t")))
            )
            if continuation:
                block.extend(gap)
            else:
                blocks.append(block)
                block = []
                has_list = False
            gap = []
        block.append(line)
        has_list = has_list or list_item
    if block:
        blocks.append(block)
    return blocks


def line_text(lines: list[Line]) -> str:
    return "\n".join(line.text for line in lines)


def token_estimate(text: str) -> int:
    """Use one approximate token per four UTF-8 bytes, rounded up."""
    return (len(text.encode("utf-8")) + 3) // 4


def section_chunks(section: Section) -> list[list[Line]]:
    chunks = []
    pending = []
    separator = Line("", 0, 0)
    for block in semantic_blocks(section.lines):
        candidate = pending + [separator] + block if pending else block
        if pending and token_estimate(line_text(candidate)) > MAX_TOKENS:
            chunks.append(pending)
            pending = block
        else:
            pending = candidate
    if pending:
        chunks.append(pending)

    # Move complete blocks from the previous chunk when a small tail can be balanced.
    if len(chunks) > 1 and token_estimate(line_text(chunks[-1])) < MIN_TOKENS:
        previous, tail = chunks[-2:]
        best = abs(token_estimate(line_text(previous)) - token_estimate(line_text(tail)))
        for boundary, line in enumerate(previous):
            if line is not separator:
                continue
            left = previous[:boundary]
            right = previous[boundary + 1 :] + [separator] + tail
            left_tokens, right_tokens = (token_estimate(line_text(part)) for part in (left, right))
            if right_tokens <= MAX_TOKENS and abs(left_tokens - right_tokens) < best:
                chunks[-2:] = [left, right]
                best = abs(left_tokens - right_tokens)
    return chunks


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")


def build_outputs(project_root: Path) -> dict[Path, bytes]:
    inventory, documents = read_inventory(project_root)
    license_content = checked_blob(project_root, LICENSE_PATH, inventory["license_blob_sha"])
    if not license_content.strip():
        raise ValueError("The preserved upstream license is empty")
    return render_outputs(
        CORPUS,
        inventory,
        documents,
        lambda document: checked_blob(project_root, document["raw_path"], document["blob_sha"]),
    )


def render_outputs(
    corpus: Path,
    inventory: dict,
    documents: list[dict],
    read_raw: Callable[[dict], bytes],
) -> dict[Path, bytes]:
    outputs, manifest, chunks, first_by_hash = {}, [], [], {}
    commit = inventory["commit"]
    source_root = f"https://github.com/{REPOSITORY}/blob/{commit}/"
    for document in documents:
        raw = read_raw(document)
        document_id = document["document_id"]
        upstream_path = document["upstream_path"]
        source_uri = source_root + upstream_path
        lines = normalize(raw, source_uri, upstream_path)
        normalized = (line_text(lines).strip("\n") + "\n").encode("utf-8")
        normalized_path = f"normalized/{document_id}.md"
        outputs[corpus / normalized_path] = normalized

        document_sections = sections(lines, document["title"])
        ordinal = 0
        for section in document_sections:
            for group in section_chunks(section):
                ordinal += 1
                chunk_id = f"{document_id}:{commit[:12]}:{ordinal:04d}"
                text = line_text(group)
                text_hash = sha256(text.encode("utf-8"))
                first_chunk = first_by_hash.setdefault(text_hash, chunk_id)
                first_line, last_line = group[0].start, group[-1].end
                chunks.append({
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "version": inventory["tag"],
                    "commit": commit,
                    "section_path": section.path,
                    "ordinal": ordinal,
                    "source_uri": source_uri,
                    "source_locator": f"{source_uri}#L{first_line}-L{last_line}",
                    "source_line_start": first_line,
                    "source_line_end": last_line,
                    "text": text,
                    "text_hash": text_hash,
                    "token_estimate": token_estimate(text),
                    "license_path": LICENSE_PATH,
                    "duplicate_of": first_chunk if first_chunk != chunk_id else None,
                })
        if not ordinal:
            raise ValueError(f"Document has no chunkable content: {upstream_path}")

        manifest.append({
            "document_id": document_id,
            "title": document["title"],
            "upstream_path": upstream_path,
            "raw_path": document["raw_path"],
            "blob_sha": document["blob_sha"],
            "repository": REPOSITORY,
            "version": inventory["tag"],
            "commit": commit,
            "source_uri": source_uri,
            "source_type": "official_documentation",
            "retrieved_at": inventory["retrieved_at"],
            "language": "en",
            "access_scope": "public",
            "license": inventory["license"],
            "license_path": LICENSE_PATH,
            "license_blob_sha": inventory["license_blob_sha"],
            "normalized_path": normalized_path,
            "raw_sha256": sha256(raw),
            "normalized_sha256": sha256(normalized),
            "processing_status": "normalized",
            "section_tree": [
                {"section_path": section.path, "heading_line": section.heading_line}
                for section in document_sections
            ],
            "chunk_count": ordinal,
        })
    outputs[corpus / "manifest.jsonl"] = jsonl(manifest)
    outputs[corpus / "chunks.jsonl"] = jsonl(chunks)
    return outputs


def sync_outputs(project_root: Path, outputs: dict[Path, bytes], check: bool) -> None:
    normalized = safe_path(project_root, CORPUS / "normalized")
    paths = {relative: safe_path(project_root, relative) for relative in outputs}
    expected = {path.name for path in paths.values() if path.parent == normalized}
    if normalized.is_dir() and any(entry.name not in expected for entry in normalized.iterdir()):
        raise ValueError("Unexpected entries in data/educational/normalized")

    changed = []
    for relative, path in paths.items():
        if path.exists() and not path.is_file():
            raise ValueError(f"Expected an output file: {relative.as_posix()}")
        if not path.is_file() or path.read_bytes() != outputs[relative]:
            changed.append(relative)

    if check and changed:
        names = ", ".join(path.as_posix() for path in changed)
        raise ValueError(f"Outputs differ from reproducible corpus: {names}")
    if not changed:
        return

    normalized.mkdir(exist_ok=True)
    # Stage before replacing any existing output. Each replacement is atomic.
    staged = {}
    try:
        for relative in changed:
            path = paths[relative]
            with NamedTemporaryFile(dir=path.parent, prefix=".prepare-", delete=False) as file:
                temporary = Path(file.name)
                staged[path] = temporary
                file.write(outputs[relative])
        for path, temporary in staged.items():
            temporary.replace(path)
    finally:
        for temporary in staged.values():
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with outputs without writing")
    arguments = parser.parse_args()
    project_root = Path(__file__).resolve().parents[1]
    try:
        outputs = build_outputs(project_root)
        sync_outputs(project_root, outputs, arguments.check)
    except (OSError, ValueError) as error:
        print(f"Preparation failed: {error}", file=sys.stderr)
        return 1

    document_count = outputs[CORPUS / "manifest.jsonl"].count(b"\n")
    chunk_count = outputs[CORPUS / "chunks.jsonl"].count(b"\n")
    action = "Verified" if arguments.check else "Prepared"
    print(f"{action} {document_count} documents and {chunk_count} chunks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
