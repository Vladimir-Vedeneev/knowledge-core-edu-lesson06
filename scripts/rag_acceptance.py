"""Record live RAG-03 evidence against the pinned educational corpus."""

import argparse
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from scripts.prepare_corpus import safe_path


ROOT = Path(__file__).absolute().parents[1]
REPORTS = Path("reports/RAG-03")
QUESTION_SET = Path("evaluation/RAG-01/questions.jsonl")
INDEPENDENT_SET = Path("evaluation/RAG-03/independent.jsonl")
ARTIFACT_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
DOCUMENT = "remote-config"
SMALL = "text-embedding-3-small"
LARGE = "text-embedding-3-large"
LIFECYCLE_QUERY = "Remote Config server configuration poll"
HALT_REASONS = {
    "authentication", "permission_denied", "rate_limit", "connection", "timeout",
    "index_pending", "index_empty", "index_corrupt", "index_model_mismatch", "index_unsafe_path",
}


class EvidenceError(RuntimeError):
    """A failed check described by a local machine-readable label."""


class InjectedBuildFailure(RuntimeError):
    """Intentional local failure used to verify generation preservation."""


def json_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def usage_delta(before: dict, after: dict) -> dict:
    delta = {key: value - before[key] for key, value in after.items() if key != "by_model"}
    delta["by_model"] = {}
    for model, counters in after["by_model"].items():
        previous = before["by_model"].get(model, {})
        change = {key: value - previous.get(key, 0) for key, value in counters.items()}
        if any(change.values()):
            delta["by_model"][model] = change
    return delta


def inspect_result(case: dict, result: dict) -> dict:
    diagnostics = result["diagnostics"]
    channels = {name: diagnostics[name]["hits"] for name in ("vector", "bm25")}
    channels["rrf"] = diagnostics["final_context"]
    ranks = {name: {hit["chunk_id"]: hit["rank"] for hit in hits} for name, hits in channels.items()}
    sources = {source["chunk_id"]: source for source in result["sources"]}
    cited_ids = {
        citation["chunk_id"] for claim in result["claims"] for citation in claim["evidence"]
    }
    expected = {}
    for source in case["expected_sources"]:
        chunk_id = source["chunk_id"]
        observed = sources.get(chunk_id, {})
        expected[chunk_id] = {
            **{name: ranking.get(chunk_id) for name, ranking in ranks.items()},
            "cited": bool(observed) and all(observed.get(key) == value for key, value in source.items()),
            "source_locator": observed.get("source_locator"),
        }
    status = "answered" if case["answerability"] == "answerable" else "insufficient"
    return {
        "both_channels_ok": all(diagnostics[name]["state"] == "ok" for name in ("vector", "bm25")),
        "answerability_matches": result["status"] == status,
        "citations_from_context": cited_ids == sources.keys() and cited_ids <= ranks["rrf"].keys(),
        "semantic_review_ok": diagnostics["verification"]["state"] == "ok",
        "expected_sources": expected,
        "expected_sources_in_context": all(source["rrf"] is not None for source in expected.values()),
        "expected_sources_cited": all(source["cited"] for source in expected.values()),
        "fact_review": "pending",
    }


def safe_details(value):
    """Keep local evidence readable while removing credential-like output."""
    from html import unescape
    from urllib.parse import unquote

    from knowledge_core.corpus_sources import CREDENTIAL, PLACEHOLDERS, PRIVATE_REFERENCE

    if isinstance(value, dict):
        return {key: safe_details(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_details(item) for item in value]
    if not isinstance(value, str):
        return value
    if PRIVATE_REFERENCE.search(unquote(unescape(value))):
        return "[redacted private reference]"
    return CREDENTIAL.sub(
        lambda match: match[0] if (match["value"] or match[0]).casefold() in PLACEHOLDERS else "[redacted credential]",
        value,
    )


def stop_reason(result: dict) -> str | None:
    diagnostics = result["diagnostics"]
    reasons = (
        result.get("error"), diagnostics["vector"].get("error"),
        diagnostics["bm25"].get("error"), diagnostics["bm25"].get("translation_error"),
        diagnostics["verification"].get("error"),
    )
    return next((reason for reason in reasons if reason in HALT_REASONS), None)


def baseline(path: Path, questions: list[dict]) -> int:
    if path.exists():
        seen = {row["question_id"] for row in json_rows(path)}
    else:
        seen = set()
    independent = questions[0]["question_id"].startswith("RAG-03-H")
    if any(question_id.startswith("RAG-03-H") != independent for question_id in seen):
        raise EvidenceError("existing_artifact_uses_different_question_set")
    remaining = [case for case in questions if case["question_id"] not in seen]
    skipped = len(questions) - len(remaining)
    if not remaining:
        print(f"recorded=0 existing={skipped} answered=0 insufficient=0 errors=0")
        return 0

    from knowledge_core.rag import RagService

    service = RagService(ROOT)
    counts = dict.fromkeys(("answered", "insufficient", "error"), 0)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        for case in remaining:
            before = service.provider.usage()
            started = perf_counter()
            try:
                result = service.query(case["question"])
                checks = inspect_result(case, result)
            except Exception as error:
                result, checks = None, None
                failure = type(error).__name__
            else:
                failure = None
            row = {
                **case,
                "result": result,
                "runner_error": failure,
                "checks": checks,
                "usage": usage_delta(before, service.provider.usage()),
                "elapsed_ms": round((perf_counter() - started) * 1000, 1),
            }
            stream.write(json.dumps(safe_details(row), ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            counts[result["status"] if result else "error"] += 1
            if failure or stop_reason(result):
                break
    print(f"recorded={sum(counts.values())} existing={skipped} "
          f"answered={counts['answered']} insufficient={counts['insufficient']} errors={counts['error']}")
    return int(bool(counts["error"] or sum(counts.values()) != len(remaining)))


def require(condition: bool, label: str) -> None:
    if not condition:
        raise EvidenceError(label)


def scoped_bundle(bundle, version: str):
    documents = tuple(document for document in bundle.documents if document.metadata["document_id"] == DOCUMENT)
    require(len(documents) == 1 and documents[0].metadata["version"] == version, "wrong_approved_bundle_version")
    return replace(bundle, documents=documents)


def rejection(manager, model: str) -> str | None:
    from knowledge_core.indexes import IndexUnavailable

    try:
        with manager.open(model):
            return None
    except IndexUnavailable as error:
        return error.reason


def search_generation(manager, model: str, vector: list[float], expected_ids: set[str]) -> dict:
    with manager.open(model) as active:
        status = dict(active.status)
        vector_hits = active.vector_search(vector, top=len(expected_ids))
        bm25_hits = active.lexical_search(LIFECYCLE_QUERY, top=len(expected_ids))
        require(active.chunks_by_id.keys() == expected_ids, "active_chunks_do_not_match_bundle")
    require({hit["chunk_id"] for hit in vector_hits} == expected_ids, "vector_chunks_do_not_match_bundle")
    require(bm25_hits and {hit["chunk_id"] for hit in bm25_hits} <= expected_ids, "bm25_chunks_do_not_match_bundle")
    require(status["index_status"] == "ready"
            and status["generation_id"] == status["vector_generation_id"] == status["bm25_generation_id"],
            "inconsistent_generation_pointers")
    return {"status": status, "vector_hits": vector_hits, "bm25_hits": bm25_hits}


def inject_failed_build(manager, model: str) -> str:
    def fail_embedding(_texts: list[str], _model: str) -> list[list[float]]:
        raise InjectedBuildFailure("embedding_callback")

    try:
        manager.build(model, fail_embedding)
    except InjectedBuildFailure:
        return "embedding_callback"
    raise EvidenceError("injected_failure_did_not_propagate")


def require_unchanged_search(before: dict, after: dict) -> None:
    require(after["status"] == before["status"], "failed_build_changed_active_generation")
    for channel in ("vector_hits", "bm25_hits"):
        require([hit["chunk_id"] for hit in after[channel]] == [hit["chunk_id"] for hit in before[channel]],
                "failed_build_changed_search_results")


def lifecycle_checks(provider, root: Path, stages: dict) -> None:
    from knowledge_core.corpus_sources import load_bundle
    from knowledge_core.corpus_store import CorpusStore
    from knowledge_core.indexes import IndexManager

    old = scoped_bundle(load_bundle(ROOT, "remote-config-v1-0-2"), "v1.0.2")
    new = scoped_bundle(load_bundle(ROOT, "initial"), "v1.1.2")
    old_ids = {chunk["chunk_id"] for chunk in old.documents[0].chunks}
    new_ids = {chunk["chunk_id"] for chunk in new.documents[0].chunks}
    require(bool(old_ids and new_ids and not old_ids & new_ids), "version_ids_overlap")
    stages["bundle_chunks"] = {old.bundle_id: sorted(old_ids), new.bundle_id: sorted(new_ids)}

    store = CorpusStore(root)
    manager = IndexManager(root)
    store.apply_bundle(old)
    manager.build(SMALL, provider.embed)
    [small_vector] = provider.embed([LIFECYCLE_QUERY], SMALL)
    earlier = search_generation(manager, SMALL, small_vector, old_ids)
    stages["initial_small"] = earlier
    require(earlier["status"]["embedding_dimension"] == 1536, "unexpected_small_dimension")

    stages["replacement"] = store.apply_bundle(new, replace_document_id=DOCUMENT)
    pending = search_generation(manager, SMALL, small_vector, old_ids)
    stages["pending_replacement_search"] = pending
    candidate = pending["status"]["candidate_snapshot_id"]
    require(pending["status"]["corpus_update_pending"] is True
            and pending["status"]["candidate_index_status"] == "pending"
            and candidate is not None and candidate != pending["status"]["snapshot_id"],
            "replacement_candidate_not_pending")
    require(pending["status"]["snapshot_id"] == earlier["status"]["snapshot_id"]
            and pending["status"]["generation_id"] == earlier["status"]["generation_id"],
            "pending_build_changed_published_generation")

    stages["pending_injected_failure"] = inject_failed_build(manager, SMALL)
    after_pending_failure = search_generation(manager, SMALL, small_vector, old_ids)
    stages["pending_search_after_injected_failure"] = after_pending_failure
    require_unchanged_search(pending, after_pending_failure)

    manager.build(SMALL, provider.embed)
    fresh = search_generation(manager, SMALL, small_vector, new_ids)
    stages["replacement_small"] = fresh
    require(fresh["status"]["embedding_dimension"] == 1536, "unexpected_replacement_dimension")
    require(fresh["status"]["snapshot_id"] == candidate, "replacement_candidate_not_published")
    require(fresh["status"]["corpus_update_pending"] is False, "published_replacement_still_pending")
    require(fresh["status"]["generation_id"] != earlier["status"]["generation_id"], "replacement_generation_unchanged")

    stages["model_rejection"] = rejection(manager, LARGE)
    require(stages["model_rejection"] == "index_model_mismatch", "incompatible_model_opened")
    manager.build(LARGE, provider.embed)
    [large_vector] = provider.embed([LIFECYCLE_QUERY], LARGE)
    upgraded = search_generation(manager, LARGE, large_vector, new_ids)
    stages["replacement_large"] = upgraded
    require(upgraded["status"]["embedding_dimension"] == 3072, "unexpected_large_dimension")
    require(upgraded["status"]["generation_id"] != fresh["status"]["generation_id"], "model_generation_unchanged")
    require(upgraded["status"]["snapshot_id"] == fresh["status"]["snapshot_id"], "model_change_replaced_corpus")

    stages["injected_failure"] = inject_failed_build(manager, LARGE)
    after_failure = search_generation(manager, LARGE, large_vector, new_ids)
    stages["after_injected_failure"] = after_failure
    require_unchanged_search(upgraded, after_failure)


def lifecycle(path: Path) -> int:
    if path.exists():
        prior = json.loads(path.read_text(encoding="utf-8"))
        print(f"recorded=0 existing=1 complete={int(prior['complete'])}")
        return int(not prior["complete"])

    from knowledge_core.openai_provider import OpenAIProvider

    provider = OpenAIProvider()
    run = {"complete": False, "document_id": DOCUMENT, "query": LIFECYCLE_QUERY, "stages": {}}
    started = perf_counter()
    try:
        with TemporaryDirectory(prefix="knowledge-core-live-") as temporary:
            lifecycle_checks(provider, Path(temporary), run["stages"])
    except Exception as error:
        run["error"] = error_label(error)
    else:
        run["complete"] = True
    run["elapsed_ms"] = round((perf_counter() - started) * 1000, 1)
    run["usage"] = provider.usage()
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(safe_details(run), stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    print(f"recorded=1 existing=0 complete={int(run['complete'])} stages={len(run['stages'])}")
    return int(not run["complete"])


def error_label(error: Exception) -> str:
    if isinstance(error, EvidenceError):
        return str(error)
    reason = getattr(error, "reason", None)
    if isinstance(reason, str) and re.fullmatch(r"[a-z_]{1,60}", reason):
        return reason
    return type(error).__name__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    query_parser = subcommands.add_parser("baseline", help="append the missing pinned evaluation questions")
    query_parser.add_argument("--suite", choices=("baseline", "independent"), default="baseline")
    query_parser.add_argument("--question-id", action="append", default=[])
    query_parser.add_argument("--artifact", metavar="RUN-SLUG",
                              help="record explicit question IDs in a separate evidence file for a targeted retry")
    subcommands.add_parser("lifecycle", help="verify version and generation changes in a fresh temporary store")
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith("--") and argv[0] != "--help":
        argv.insert(0, "baseline")
    args = parser.parse_args(argv)
    try:
        if args.command == "lifecycle":
            return lifecycle(safe_path(ROOT, REPORTS / "live_lifecycle.json"))
        independent = args.suite == "independent"
        default_artifact = "live_holdout" if independent else "live_results"
        artifact = args.artifact or default_artifact
        if not ARTIFACT_NAME.fullmatch(artifact):
            parser.error("--artifact must be a lowercase run slug")
        if artifact != default_artifact and not args.question_id:
            parser.error("a custom artifact requires one or more explicit question IDs")
        questions = json_rows(safe_path(ROOT, INDEPENDENT_SET if independent else QUESTION_SET))
        chosen = set(args.question_id)
        if not chosen <= {case["question_id"] for case in questions}:
            parser.error("choose question IDs from the selected question set")
        return baseline(safe_path(ROOT, REPORTS / f"{artifact}.jsonl"),
                        [case for case in questions if not chosen or case["question_id"] in chosen])
    except Exception as error:
        print(f"error={error_label(error)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
