"""Read-only map of the published educational document structure."""

import hashlib
import json
from collections import Counter, defaultdict

from knowledge_core.corpus_store import CorpusStore
from scripts.prepare_corpus import DOCS_PREFIX


AREA_LABELS = {
    "general": "Общее",
    "getting-started": "Начало работы",
    "guides": "Руководства",
    "reference": "Справочник",
    "user-guide": "Руководство пользователя",
}


def _node_id(kind: str, *parts: object) -> str:
    identity = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return f"{kind}:{hashlib.sha256(identity.encode('utf-8')).hexdigest()}"


def _contains(source: str, target: str) -> dict:
    return {"source": source, "target": target, "kind": "contains"}


def _document_graph(document: dict, chunks: list[dict], area: str) -> tuple[list[dict], list[dict]]:
    document_id, version = document["document_id"], document["version"]
    source_uri = document["source_uri"]
    root = _node_id("document", document_id, version)
    shared = {"document_id": document_id, "version": version, "area": area}
    nodes = [{
        **shared, "id": root, "kind": "document", "label": document["title"], "section_path": [],
        "source_locator": source_uri,
    }]
    edges = []
    sections = defaultdict(list)
    for section in document["section_tree"]:
        path = tuple(section["section_path"])
        heading_line = section["heading_line"]
        identifier = _node_id("section", document_id, version, path, heading_line)
        if heading_line is not None:
            locator = f"{source_uri}#L{heading_line}"
        else:
            locator = chunks[0]["source_locator"]
        nodes.append({
            **shared, "id": identifier, "kind": "section", "label": path[-1],
            "section_path": list(path), "source_locator": locator,
        })
        parent = sections.get(path[:-1])
        edges.append(_contains(parent[-1][1] if parent else root, identifier))
        sections[path].append((heading_line or 0, identifier))

    for chunk in chunks:
        path = tuple(chunk["section_path"])
        identifier = chunk["chunk_id"]
        node = {
            **shared, "id": identifier, "kind": "chunk", "label": f"Фрагмент {chunk['ordinal']}",
            "section_path": list(path), "source_locator": chunk["source_locator"],
        }
        if "token_estimate" in chunk:
            node["token_estimate"] = chunk["token_estimate"]
        nodes.append(node)
        parent = next(
            (section for line, section in reversed(sections[path]) if line <= chunk["source_line_start"]),
            root,
        )
        edges.append(_contains(parent, identifier))
    return nodes, edges


def knowledge_graph(store: CorpusStore) -> dict:
    candidate, serving, documents, chunks = store.graph_corpus()
    document_chunks = defaultdict(list)
    for chunk in chunks:
        document_chunks[chunk["document_id"]].append(chunk)

    nodes, edges = [], []
    area_counts = Counter()
    for document in documents:
        path = document["upstream_path"].removeprefix(DOCS_PREFIX)
        folder, separator, _ = path.partition("/")
        area = folder if separator else "general"
        area_counts[area] += 1
        members, links = _document_graph(document, document_chunks[document["document_id"]], area)
        nodes.extend(members)
        edges.extend(links)

    hashes = {chunk["chunk_id"]: chunk["text_hash"] for chunk in chunks}
    duplicates = 0
    for chunk in chunks:
        target = chunk["duplicate_of"]
        if target in hashes and target != chunk["chunk_id"] and hashes[target] == chunk["text_hash"]:
            edges.append({"source": chunk["chunk_id"], "target": target, "kind": "duplicate"})
            duplicates += 1

    return {
        "snapshot_id": serving["snapshot_id"],
        "candidate_snapshot_id": candidate["snapshot_id"],
        "generation_id": serving["vector_generation_id"],
        "corpus_update_pending": candidate["snapshot_id"] != serving["snapshot_id"],
        "coverage": None,
        "counts": {
            "documents": len(documents), "sections": sum(len(document["section_tree"]) for document in documents),
            "chunks": len(chunks), "duplicates": duplicates,
        },
        "areas": [
            {"id": area, "label": AREA_LABELS.get(area, area), "documents": area_counts[area]}
            for area in sorted(area_counts)
        ],
        "nodes": nodes,
        "edges": edges,
    }
