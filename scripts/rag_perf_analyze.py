"""Prepare blinded reviews and summarize local RAG-PERF-01 evidence."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from math import isfinite
from pathlib import Path
from statistics import fmean, median

from knowledge_core.openai_provider import evidence_blocks
from knowledge_core.retrieval import fuse
from scripts.rag_perf import PerfError, assert_public, text_file


REQUEST_ID = re.compile(r"[0-9a-f]{32}")
SUCCESS = {"answered", "insufficient"}
SOURCE_FIELDS = ("chunk_id", "document_id", "section_path", "source_locator", "version")
BLIND_ERRORS = {
    "invalid_answer", "invalid_question", "search_channel_failed", "unconfirmed_citation", "verification_failed",
}
REVIEW_VERDICTS = {"PASS", "PARTIAL", "FAIL", "BLOCKED", "PENDING", "SKIP"}
TOKEN_FIELDS = ("input_tokens", "output_tokens", "reasoning_tokens", "cached_input_tokens", "cache_write_tokens")
COST_FIELDS = ("standard_cost_usd_before_cache", "conservative_cost_usd")


def read_runs(inputs: list[Path]) -> list[dict]:
    rows = []
    for path in inputs:
        lines = text_file(path, ".jsonl").read_bytes().splitlines(keepends=True)
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                if index == len(lines) - 1 and not line.endswith(b"\n"):
                    # The live writer may be appending this final record.
                    continue
                raise PerfError("invalid_run_record") from None
            if not isinstance(row, dict):
                raise PerfError("invalid_run_record")
            assert_public(row)
            rows.append(row)
    return rows


def select(record: dict, keys: tuple[str, ...]) -> dict:
    return {key: record[key] for key in keys}


def for_review(row: dict) -> dict | None:
    result = row.get("result")
    if not result:
        if row.get("status") == "skip":
            return None
        raise PerfError("missing_run_result")
    request_id = result.get("request_id")
    status = result["status"]
    if (not isinstance(request_id, str) or not REQUEST_ID.fullmatch(request_id)
            or status not in SUCCESS | {"error"} or status != row["status"]):
        raise PerfError("invalid_review_record")
    blind = {
        **select(row, ("question_id", "question", "repeat")),
        "request_id": request_id,
        "status": status,
        "answer": "",
        "claims": [],
        "sources": [],
        "final_context": [select(chunk, (*SOURCE_FIELDS, "text"))
                          for chunk in result["diagnostics"]["final_context"]],
    }
    if status in SUCCESS:
        blind["answer"] = result["answer"]
        blind["claims"] = [
            {"text": claim["text"], "evidence": [
                select(citation, ("chunk_id", "block", "quotation")) for citation in claim["evidence"]
            ]}
            for claim in result["claims"]
        ]
        blind["sources"] = [select(source, SOURCE_FIELDS) for source in result["sources"]]
    elif result.get("error") in BLIND_ERRORS:
        blind["reason"] = result["error"]
    assert_public(blind)
    return blind


def write_blind(rows: list[dict], destination: Path) -> None:
    review = [projected for row in rows if (projected := for_review(row)) is not None]
    if len({row["request_id"] for row in review}) != len(review):
        raise PerfError("duplicate_review_request_id")
    if not review:
        raise PerfError("no_reviewable_runs")
    review.sort(key=lambda row: (row["question_id"], row["request_id"]))
    with text_file(destination, ".jsonl").open("x", encoding="utf-8", newline="\n") as output:
        for row in review:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Exported {len(review)} blinded runs, {len(rows) - len(review)} skipped without request IDs")


def read_reviews(paths: list[Path]) -> dict[str, str]:
    verdicts = {}
    for path in paths:
        with text_file(path, ".csv").open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not {"request_id", "verdict"} <= set(reader.fieldnames or ()):
                raise PerfError("invalid_review_columns")
            for row in reader:
                assert_public(row)
                request_id, verdict = row["request_id"].strip(), row["verdict"].strip().upper()
                if not REQUEST_ID.fullmatch(request_id) or verdict not in REVIEW_VERDICTS:
                    raise PerfError("invalid_review_verdict")
                if request_id in verdicts:
                    raise PerfError("duplicate_review_verdict")
                verdicts[request_id] = verdict
    return verdicts


def structurally_valid(row: dict) -> bool:
    if row["status"] not in SUCCESS:
        return False
    result = row["result"]
    if result["status"] != row["status"] or not result["answer"].strip():
        return False
    diagnostics = result["diagnostics"]
    if any(diagnostics[channel]["state"] != "ok" for channel in ("vector", "bm25", "verification")):
        return False
    if diagnostics["verification"]["verdict"] != row["status"]:
        return False
    if row["status"] == "insufficient":
        return not (result["claims"] or result["sources"])

    chunks = diagnostics["final_context"]
    context = {chunk["chunk_id"]: chunk for chunk in chunks}
    if len(context) != len(chunks) or not result["claims"] or not result["sources"]:
        return False
    for source in result["sources"]:
        actual = context.get(source["chunk_id"])
        if not actual or select(actual, SOURCE_FIELDS) != select(source, SOURCE_FIELDS):
            return False
    for claim in result["claims"]:
        if not claim["text"].strip() or not claim["evidence"]:
            return False
        for evidence in claim["evidence"]:
            actual = context.get(evidence["chunk_id"])
            if not actual or not evidence["quotation"] or evidence["quotation"] not in actual["text"]:
                return False
    return {citation["chunk_id"] for claim in result["claims"] for citation in claim["evidence"]} == {
        source["chunk_id"] for source in result["sources"]
    }


def latency(rows: list[dict], prefix: str) -> dict:
    values = []
    for row in rows:
        value = row["timing_ms"]["server_ms"]
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise PerfError("invalid_server_latency")
        values.append(value)
    values.sort()
    # Nearest rank is ceil(0.90 * n) with one-based indexing.
    n = len(values)
    metrics = dict.fromkeys(("min", "mean", "median", "p90", "max"), "N/A")
    if n:
        metrics = {
            "min": values[0], "mean": round(fmean(values), 3), "median": median(values),
            "p90": values[(9 * n + 9) // 10 - 1], "max": values[-1],
        }
    return {f"{prefix}_n": n, **{f"{prefix}_{key}": value for key, value in metrics.items()}}


def usage(calls: list[dict]) -> dict:
    observed = {"calls_n": len(calls)}
    for field in TOKEN_FIELDS + COST_FIELDS:
        values = [call[field] for call in calls if call.get(field) is not None]
        if field in TOKEN_FIELDS:
            if any(type(value) is not int or value < 0 for value in values):
                raise PerfError("invalid_usage_tokens")
        else:
            values = [Decimal(str(value)) for value in values]
            if any(not value.is_finite() or value < 0 for value in values):
                raise PerfError("invalid_usage_cost")
        observed[f"{field}_observed_total"] = sum(values) if values else "N/A"
        observed[f"{field}_observed_calls_n"] = len(values)
        observed[f"{field}_missing_calls_n"] = len(calls) - len(values)
    return observed


def summarize(rows: list[dict], reviews: dict[str, str]) -> list[dict]:
    groups = defaultdict(list)
    request_ids = set()
    for row in rows:
        if row["status"] not in SUCCESS | {"error", "skip"}:
            raise PerfError("invalid_benchmark_outcome")
        if row["status"] != "skip":
            request_id = row["result"]["request_id"]
            if not REQUEST_ID.fullmatch(request_id) or request_id in request_ids:
                raise PerfError("invalid_or_duplicate_run_request_id")
            request_ids.add(request_id)
        groups[row["phase"], row["profile"]].append(row)
    if not groups:
        raise PerfError("no_benchmark_runs")
    if not reviews.keys() <= request_ids:
        raise PerfError("review_for_unknown_request_id")

    summary = []
    for (phase, profile), group in sorted(groups.items()):
        outcomes = Counter(row["status"] for row in group)
        joined = Counter(reviews.get(row["result"]["request_id"], "UNREVIEWED")
                         for row in group if row["status"] != "skip")
        structural = [row for row in group if structurally_valid(row)]
        semantic = [row for row in structural if reviews.get(row["result"]["request_id"]) == "PASS"]
        summary.append({
            "phase": phase, "profile": profile, "runs_n": len(group),
            **{f"{status}_n": outcomes[status] for status in ("answered", "insufficient", "error", "skip")},
            "non_structural_success_n": outcomes["answered"] + outcomes["insufficient"] - len(structural),
            **{f"review_{state.lower()}_n": joined[state] for state in sorted(REVIEW_VERDICTS | {"UNREVIEWED"})},
            "all_observed_runs_semantically_eligible": len(semantic) == len(group),
            **latency(structural, "server_ms_structural"),
            **latency(semantic, "server_ms_semantic"),
            **usage([call for row in group for call in row.get("calls", [])]),
        })
    controls = {row["phase"]: row["server_ms_structural_median"] for row in summary if row["profile"] == "A"}
    for row in summary:
        base = controls.get(row["phase"])
        observed = row["server_ms_structural_median"]
        row["structural_median_improvement_vs_A_pct"] = (
            round(100 * (base - observed) / base, 2)
            if isinstance(base, (int, float)) and base > 0 and isinstance(observed, (int, float))
            else "N/A"
        )
    return summary


def write_summary(rows: list[dict], reviews: dict[str, str], destination: Path) -> None:
    summary = summarize(rows, reviews)
    # Decimal costs are emitted directly by DictWriter, preserving their precision.
    for row in summary:
        assert_public({key: str(value) for key, value in row.items()})
    with text_file(destination, ".csv").open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Summarized {len(rows)} runs across {len(summary)} phase/profile groups")


def audit_run(row: dict, chunks: dict) -> list[str]:
    issues = []
    result = row.get("result", {})
    diagnostic = result.get("diagnostics", {})
    if result.get("status") not in SUCCESS:
        return [result.get("error", "no_completed_result")]

    vector, bm25 = diagnostic["vector"], diagnostic["bm25"]
    if vector["state"] != "ok" or bm25["state"] != "ok" or bm25.get("translation_error"):
        issues.append("search_channel_or_lexical_error")
    context = diagnostic["final_context"]
    expected = fuse(vector["hits"], bm25["hits"], chunks, top=8, token_budget=3200)
    if len(expected) != len(context) or any(ranked != {key: item[key] for key in ranked}
                                            for ranked, item in zip(expected, context)):
        issues.append("rrf_context_mismatch")

    context_ids = {item["chunk_id"] for item in context}
    documents = [*vector["hits"], *bm25["hits"], *context, *result["sources"]]
    if any(item["chunk_id"] not in chunks or
           select(item, SOURCE_FIELDS) != select(chunks[item["chunk_id"]], SOURCE_FIELDS) for item in documents):
        issues.append("source_metadata_mismatch")
    if any(chunks[item["chunk_id"]]["text"] != item["text"] for item in context):
        issues.append("context_text_mismatch")

    cited_ids = set()
    for claim in result["claims"]:
        for citation in claim["evidence"]:
            chunk_id, block = citation["chunk_id"], citation["block"]
            exact = evidence_blocks(chunks[chunk_id]["text"]) if chunk_id in context_ids else []
            if not 1 <= block <= len(exact) or exact[block - 1] != citation["quotation"]:
                issues.append("citation_block_mismatch")
            cited_ids.add(chunk_id)
    if cited_ids != {source["chunk_id"] for source in result["sources"]}:
        issues.append("cited_source_sets_mismatch")
    if result["status"] == "insufficient" and (result["claims"] or result["sources"]):
        issues.append("insufficient_result_has_claims_or_sources")

    calls = row["calls"]
    if Counter(call["stage"] for call in calls if call["status"] == "completed") != {
        "embedding": 1, "lexical": 1, "answer": 1, "verification": 1,
    } or diagnostic["verification"]["state"] != "ok":
        issues.append("live_call_or_verification_mismatch")
    if row["phase"] == "final" and any(call.get("service_tier") != "default" for call in calls if call["stage"] != "embedding"):
        issues.append("final_service_tier_mismatch")
    return sorted(set(issues))


def write_audit(rows: list[dict], chunks_path: Path, destination: Path) -> None:
    payload = text_file(chunks_path, ".jsonl").read_bytes()
    chunks = {chunk["chunk_id"]: chunk for chunk in map(json.loads, payload.splitlines())}
    failures = []
    for row in rows:
        if issues := audit_run(row, chunks):
            failures.append({"protocol_id": row["protocol_id"], "issues": issues})
    result = {"runs": len(rows), "passing": len(rows) - len(failures), "corpus_sha256": hashlib.sha256(payload).hexdigest(),
              "failures": failures, "verdict": "PASS" if rows and not failures else "FAIL"}
    assert_public(result)
    with text_file(destination, ".json").open("x", encoding="utf-8", newline="\n") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(f"Retrieval audit {result['verdict']} ({result['passing']}/{result['runs']})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    blind = commands.add_parser("blind", help="export model-blind evidence for independent review")
    summary = commands.add_parser("summary", help="aggregate benchmark runs and independent review verdicts")
    audit = commands.add_parser("audit", help="recompute exact RRF and check public source blocks")
    audit.add_argument("--chunks", type=Path, required=True)
    summary.add_argument("--review", type=Path, action="append", default=[], help="CSV with request_id and verdict")
    summary.add_argument("--suite", choices=("all", "canonical", "independent", "supplemental"), default="all")
    for command in (blind, summary, audit):
        command.add_argument("--input", type=Path, action="append", required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        rows = read_runs(args.input)
        if args.command == "blind":
            write_blind(rows, args.output)
        elif args.command == "summary":
            reviews = read_reviews(args.review)
            known_ids = {row.get("result", {}).get("request_id") for row in rows}
            if not reviews.keys() <= known_ids:
                raise PerfError("review_for_unknown_request_id")
            if args.suite != "all":
                prefix = {"canonical": "RAG-01-", "independent": "RAG-03-", "supplemental": "PERF-"}[args.suite]
                rows = [row for row in rows if row["question_id"].startswith(prefix)]
                selected_ids = {row.get("result", {}).get("request_id") for row in rows}
                reviews = {identifier: verdict for identifier, verdict in reviews.items() if identifier in selected_ids}
            write_summary(rows, reviews, args.output)
        else:
            write_audit(rows, args.chunks, args.output)
    except PerfError as error:
        parser.exit(1, f"Analysis stopped ({error}).\n")
    except (ArithmeticError, KeyError, OSError, TypeError, ValueError):
        parser.exit(1, "Analysis stopped (invalid_run_data_or_output).\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
