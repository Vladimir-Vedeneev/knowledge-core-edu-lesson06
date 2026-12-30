"""Compare OpenAI request profiles in a separate, verified educational stand."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import re
from threading import Lock
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from knowledge_core import rag
from knowledge_core.corpus_sources import CREDENTIAL, PLACEHOLDERS, PRIVATE_REFERENCE
from knowledge_core.openai_provider import OpenAIProvider, OpenAIProviderError, _sdk_error
from scripts.prepare_corpus import safe_path


ROOT = Path(__file__).resolve().parents[1]
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,100}")
MODEL_ERROR = re.compile(r"[a-z0-9_]{1,64}")
INPUT_OVERHEAD = 1024
MILLION = Decimal(1_000_000)
EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
OUTPUT_CAPS = {"answer": 3000, "verification": 6000}
SMOKE_CAP = 1200
SMOKE_QUESTION = "How do I resume the last session? Use one brief claim."
SMOKE_CONTEXT = [{
    "chunk_id": "quickstart:d8778557d325:0030",
    "document_id": "quickstart",
    "section_path": ["Hermes Agent Quickstart", "Quick Reference"],
    "source_locator": "https://github.com/NousResearch/hermes-agent/blob/d8778557d325ba4ad5c7da02ec9717c7e7b72e66/apps/docs/content/en/getting-started/quickstart.mdx#L380-L389",
    "version": "v1.1.2",
    "text": "| `hermes --continue` | Resume last session |",
}]
SMOKE_DRAFT = {"status": "answered", "claims": [{
    "text": "Run `hermes --continue` to resume the last session.",
    "evidence": [{"chunk_id": SMOKE_CONTEXT[0]["chunk_id"], "block": 1}],
}]}


class PerfError(ValueError):
    """A known local condition with a stable, public error code."""


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def safe_local_path(path: Path) -> Path:
    absolute = path.absolute()
    return safe_path(Path(absolute.anchor), Path(*absolute.parts[1:]))


def text_file(path: Path, suffix: str) -> Path:
    if path.suffix.casefold() != suffix or path.name.startswith("."):
        raise PerfError("invalid_experiment_file")
    return safe_local_path(path)


def assert_public(value) -> None:
    content = json.dumps(value, ensure_ascii=False)
    if PRIVATE_REFERENCE.search(content) or any(
        (match.group("value") or match.group()).lower() not in PLACEHOLDERS
        for match in CREDENTIAL.finditer(content)
    ):
        raise PerfError("non_public_experiment_data")


def save_row(file, row) -> None:
    assert_public(row)
    file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    file.flush()
    os.fsync(file.fileno())


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in text_file(path, ".jsonl").read_text(encoding="utf-8").splitlines() if line]


def read_object(path: Path):
    return json.loads(text_file(path, ".json").read_text(encoding="utf-8"))


def decimal_price(value, *, positive=False):
    try:
        amount = Decimal(str(value))
    except (ValueError, InvalidOperation):
        raise PerfError("invalid_budget_or_rate") from None
    if not amount.is_finite() or amount < 0 or (positive and amount == 0):
        raise PerfError("invalid_budget_or_rate")
    return amount


@dataclass(frozen=True)
class Rate:
    input_usd: Decimal
    output_usd: Decimal
    cache_write_usd: Decimal
    efforts: frozenset[str]

    def upper_cost(self, input_tokens: int, output_tokens: int) -> Decimal:
        return (max(self.input_usd, self.cache_write_usd) * input_tokens + self.output_usd * output_tokens) / MILLION


def rates(value) -> dict[str, Rate]:
    if not isinstance(value.get("as_of"), str) or not value["as_of"]:
        raise PerfError("missing_rate_date")
    result = {}
    for model, entry in value["models"].items():
        efforts = frozenset(entry.get("efforts", []))
        if not IDENTIFIER.fullmatch(model) or efforts - EFFORTS:
            raise PerfError("invalid_catalog_mode")
        input_usd = decimal_price(entry["input_usd"], positive=True)
        output_usd = decimal_price(entry["output_usd"])
        result[model] = Rate(input_usd, output_usd, decimal_price(entry.get("cache_write_usd", input_usd)), efforts)
    return result


@dataclass(frozen=True)
class Profile:
    id: str
    answer_model: str
    answer_effort: str
    verifier_model: str
    verifier_effort: str

    def __post_init__(self):
        if not all(isinstance(value, str) and IDENTIFIER.fullmatch(value)
                   for value in (self.id, self.answer_model, self.verifier_model)):
            raise PerfError("invalid_profile_id")
        if self.answer_effort not in EFFORTS or self.verifier_effort not in EFFORTS:
            raise PerfError("invalid_profile_effort")

    def roles(self):
        return {"answer": (self.answer_model, self.answer_effort),
                "verification": (self.verifier_model, self.verifier_effort)}


def unavailable(model: str, effort: str | None, pricing: dict[str, Rate], inventory: set[str]):
    if model not in inventory:
        return "model_not_listed"
    if model not in pricing:
        return "model_rate_missing"
    if effort is not None and effort not in pricing[model].efforts:
        return "effort_not_documented"
    return None


class Ledger:
    def __init__(self, file, existing_rows: list[dict], limit: Decimal):
        self.file = file
        self.limit = limit
        self.amounts: dict[str, Decimal] = {}
        self.guard = Lock()
        pending = set()
        for row in existing_rows:
            identifier, event = row["id"], row["event"]
            if not IDENTIFIER.fullmatch(identifier):
                raise PerfError("invalid_ledger")
            if event == "reserve" and identifier not in self.amounts:
                pending.add(identifier)
            elif event == "settle" and identifier in pending:
                pending.remove(identifier)
            else:
                raise PerfError("invalid_ledger")
            self.amounts[identifier] = decimal_price(row["amount_usd"])

    def reserve(self, identifier, stage, model, amount, input_cap, output_cap):
        with self.guard:
            if sum(self.amounts.values()) + amount > self.limit:
                raise OpenAIProviderError("experiment_budget_limit")
            self.amounts[identifier] = amount
            save_row(self.file, {"event": "reserve", "id": identifier, "stage": stage, "model": model,
                                 "amount_usd": str(amount), "input_cap": input_cap, "output_cap": output_cap})

    def settle(self, identifier, amount):
        with self.guard:
            self.amounts[identifier] = amount
            save_row(self.file, {"event": "settle", "id": identifier, "amount_usd": str(amount)})


@contextmanager
def open_ledger(path: Path, budget: Decimal):
    path = text_file(path, ".jsonl")
    lock = safe_local_path(path.with_suffix(".lock"))
    # Existence is the lock. Closing before unlinking permits cleanup on Windows.
    lock.touch(exist_ok=False)
    try:
        rows = read_rows(path) if path.exists() else []
        with path.open("a", encoding="utf-8", newline="\n") as file:
            yield Ledger(file, rows, budget)
    finally:
        lock.unlink()


def usage_token(details, name):
    value = getattr(details, name, None)
    return value if type(value) is int and value >= 0 else None


class PerfProvider(OpenAIProvider):
    def __init__(self, profile, pricing, inventory, ledger, *, client, smoke=False):
        super().__init__(client=client)
        self.roles = profile if isinstance(profile, dict) else profile.roles()
        self.pricing = pricing
        self.inventory = inventory
        self.ledger = ledger
        self.calls = []
        self.smoke = smoke

    def _request(self, kind, model, operation, **parameters):
        effort = None
        if kind in self.roles:
            model, effort = self.roles[kind]
            parameters["reasoning"] = {"effort": effort}
            parameters["max_output_tokens"] = SMOKE_CAP if self.smoke else OUTPUT_CAPS[kind]
        if kind != "embedding":
            parameters["service_tier"] = "default"
        if failure := unavailable(model, effort, self.pricing, self.inventory):
            raise OpenAIProviderError(failure)
        assert_public(parameters)
        rate = self.pricing[model]
        input_cap = len(json.dumps(parameters, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) + INPUT_OVERHEAD
        output_cap = int(parameters.get("max_output_tokens", 0))
        amount = rate.upper_cost(input_cap, output_cap)
        identifier = uuid4().hex
        try:
            self.ledger.reserve(identifier, kind, model, amount, input_cap, output_cap)
        except OpenAIProviderError:
            with self._lock:
                self.calls.append({"stage": kind, "requested_model": model, "effort": effort,
                                   "status": "blocked_before_api", "error": "experiment_budget_limit",
                                   "needed_usd": str(amount)})
            raise
        started = perf_counter()
        observed = {"ledger_id": identifier, "stage": kind, "requested_model": model, "effort": effort,
                    "requested_service_tier": parameters.get("service_tier"),
                    "max_output_tokens": output_cap, "input_tokens": None, "output_tokens": None,
                    "reasoning_tokens": None, "cached_input_tokens": None, "cache_write_tokens": None,
                    "conservative_cost_usd": None, "reserved_usd": str(amount)}

        def observe(**arguments):
            try:
                return operation(**arguments)
            except Exception as error:
                code = getattr(error, "code", None)
                if isinstance(code, str) and MODEL_ERROR.fullmatch(code):
                    observed["api_error_code"] = code
                raise

        try:
            response = super()._request(kind, model, observe, **parameters)
        except OpenAIProviderError as error:
            observed.update(status="error", error=error.reason, http_status=error.status)
            raise
        else:
            usage = getattr(response, "usage", None)
            input_tokens = usage_token(usage, "prompt_tokens" if kind == "embedding" else "input_tokens")
            actual_output = usage_token(usage, "output_tokens")
            input_details = getattr(usage, "input_tokens_details", None)
            output_details = getattr(usage, "output_tokens_details", None)
            incomplete_reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
            actual_model = getattr(response, "model", None)
            observed.update(status=getattr(response, "status", None) or "completed",
                            actual_model=actual_model, service_tier=getattr(response, "service_tier", None),
                            input_tokens=input_tokens,
                            output_tokens=actual_output, reasoning_tokens=usage_token(output_details, "reasoning_tokens"),
                            cached_input_tokens=usage_token(input_details, "cached_tokens"),
                            cache_write_tokens=usage_token(input_details, "cache_write_tokens"),
                            incomplete_reason=incomplete_reason)
            chargeable_output = 0 if kind == "embedding" else actual_output
            if input_tokens is not None and chargeable_output is not None:
                settled = rate.upper_cost(input_tokens, chargeable_output)
                self.ledger.settle(identifier, settled)
                observed["conservative_cost_usd"] = str(settled)
                observed["standard_cost_usd_before_cache"] = str(
                    (rate.input_usd * input_tokens + rate.output_usd * chargeable_output) / MILLION
                )
                if settled > amount or input_tokens > input_cap or chargeable_output > output_cap:
                    observed.update(status="error", error="usage_exceeds_reservation")
                    raise OpenAIProviderError("usage_exceeds_reservation")
            if actual_model != model and not (isinstance(actual_model, str) and re.fullmatch(
                re.escape(model) + r"-\d{4}-\d{2}-\d{2}", actual_model
            )):
                observed.update(status="error", error="unexpected_response_model")
                raise OpenAIProviderError("unexpected_response_model")
            return response
        finally:
            observed["elapsed_ms"] = rag.milliseconds(started)
            with self._lock:
                self.calls.append(observed)


def isolated_stand(path: Path) -> Path:
    stand = safe_local_path(path)
    if stand in (ROOT, *ROOT.parents):
        raise PerfError("production_stand_forbidden")
    database = safe_path(stand, Path("storage/educational/corpus.sqlite3"))
    main_database = ROOT / "storage/educational/corpus.sqlite3"
    if not database.is_file():
        raise PerfError("stand_database_missing")
    if database.samefile(main_database):
        raise PerfError("production_stand_forbidden")
    return stand


def smoke_models(profiles, pricing, inventory, ledger, client, output):
    modes = dict.fromkeys((kind, model, effort) for profile in profiles for kind, (model, effort) in profile.roles().items())
    for kind, model, effort in modes:
        row = {"phase": "smoke", "at": utc_now(), "stage": kind, "requested_model": model, "effort": effort}
        if issue := unavailable(model, effort, pricing, inventory):
            save_row(output, {**row, "status": "skip", "error": issue, "calls": []})
            continue
        provider = PerfProvider({kind: (model, effort)}, pricing, inventory, ledger, client=client, smoke=True)
        try:
            if kind == "answer":
                answer = provider.answer(SMOKE_QUESTION, SMOKE_CONTEXT, model)
                claims = rag.verify_claims(answer, SMOKE_CONTEXT)
            else:
                review = provider.review_answer(SMOKE_QUESTION, SMOKE_CONTEXT, SMOKE_DRAFT, model)
                draft = rag.verify_claims(SMOKE_DRAFT, SMOKE_CONTEXT)
                claims, _ = rag.apply_semantic_review(draft, review, SMOKE_CONTEXT)
            confirms_fixture = any("hermes --continue" in claim["text"] for claim in claims)
            row.update(status="ok" if confirms_fixture else "fixture_mismatch", structured_outputs=True)
        except OpenAIProviderError as error:
            row.update(status="error", error=error.reason, http_status=error.status)
        except ValueError:
            row.update(status="error", error="fixture_evidence_invalid")
        save_row(output, {**row, "calls": provider.calls})
        if row.get("error") in {"experiment_budget_limit", "usage_exceeds_reservation"}:
            return 2
    return 0


def bench_query(stand, profile, provider, question):
    timed = {}
    original_fuse = rag.fuse

    def observe_fuse(*args, **kwargs):
        started = perf_counter()
        try:
            return original_fuse(*args, **kwargs)
        finally:
            timed["rrf_ms"] = rag.milliseconds(started)

    class MeasuredExecutor(rag.ThreadPoolExecutor):
        def __enter__(self):
            self.started = perf_counter()
            return super().__enter__()

        def __exit__(self, *args):
            try:
                return super().__exit__(*args)
            finally:
                timed["search_wall_ms"] = rag.milliseconds(self.started)

    service = rag.RagService(stand, provider=provider, settings=rag.RagSettings(answer_model=profile.answer_model))
    started = perf_counter()
    with patch.object(rag, "fuse", observe_fuse), patch.object(rag, "ThreadPoolExecutor", MeasuredExecutor):
        result = service.query(question)
    diagnostics = result["diagnostics"]
    if diagnostics["verification"]["state"] != "not_run":
        diagnostics["verification"]["model"] = profile.verifier_model
    vector, bm25 = diagnostics["vector"], diagnostics["bm25"]
    # The two production branches share a pool. Their maximum is a lower-bound estimate.
    channel_elapsed = [item["elapsed_ms"] for item in (vector, bm25) if "elapsed_ms" in item]
    elapsed = diagnostics["elapsed_ms"]
    encode = {"server_ms": elapsed, "local_cli_ms": rag.milliseconds(started), "rrf_ms": timed.get("rrf_ms"),
              "search_parallel_lower_bound_ms": max(channel_elapsed) if channel_elapsed else None,
              "search_wall_ms": timed.get("search_wall_ms"), "generation_ms": diagnostics.get("generation_ms"),
              "verification_ms": diagnostics["verification"].get("elapsed_ms")}
    encode["other_ms"] = round(max(0, elapsed - sum(value for key, value in encode.items()
                                                  if key not in {"server_ms", "local_cli_ms", "search_parallel_lower_bound_ms"}
                                                  and value is not None)), 1)
    return result, encode


def run_bench(args, profiles, pricing, inventory, ledger, client, output):
    stand = isolated_stand(args.stand)
    cases = read_rows(args.plan)
    smoke = [row for path in args.smoke_evidence for row in read_rows(path)]
    passed = set()
    for row in smoke:
        if row.get("phase") == "smoke" and row.get("status") == "ok" and row.get("structured_outputs") is True:
            mode = (row["stage"], row["requested_model"], row["effort"])
            if any((call.get("stage"), call.get("requested_model"), call.get("effort")) == mode
                   and call.get("status") == "completed" and call.get("actual_model") and call.get("ledger_id")
                   for call in row.get("calls", [])):
                passed.add(mode)
    seen = set()
    failures = 0
    if not cases:
        raise PerfError("empty_benchmark_plan")
    for ordinal, row in enumerate(cases, start=1):
        assert_public(row)
        if set(row) != {"protocol_id", "profile", "question_id", "question", "repeat"} or not all(
            isinstance(row[key], str) and IDENTIFIER.fullmatch(row[key]) for key in ("protocol_id", "profile", "question_id")
        ) or type(row["repeat"]) is not int or row["repeat"] < 1 or not isinstance(row["question"], str):
            raise PerfError("invalid_benchmark_plan")
        if row["protocol_id"] in seen:
            raise PerfError("duplicate_protocol_id")
        seen.add(row["protocol_id"])
        profile = profiles[row["profile"]]
        issue = None
        for stage, (model, effort) in profile.roles().items():
            issue = unavailable(model, effort, pricing, inventory)
            if issue is None and (stage, model, effort) not in passed:
                issue = "structured_mode_unproven"
            if issue:
                break
        if issue:
            save_row(output, {**row, "phase": args.phase, "status": "skip", "error": issue})
            continue
        provider = PerfProvider(profile, pricing, inventory, ledger, client=client)
        result, timing = bench_query(stand, profile, provider, row["question"])
        failures += result["status"] == "error"
        save_row(output, {**row, "phase": args.phase, "at": utc_now(), "ordinal": ordinal,
                          "first_query_in_process": ordinal == 1, "model_efforts": profile.roles(),
                          "status": result["status"], "result": result, "timing_ms": timing, "calls": provider.calls})
        if result.get("error") in {"experiment_budget_limit", "usage_exceeds_reservation"} or any(
            call.get("error") in {"experiment_budget_limit", "usage_exceeds_reservation"} for call in provider.calls
        ) or result["diagnostics"]["verification"].get("error") == "experiment_budget_limit":
            return 2
    return int(bool(failures))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--budget-usd", default="2")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models")
    smoke = commands.add_parser("smoke")
    smoke.add_argument("--profiles", type=Path, required=True)
    bench = commands.add_parser("bench")
    bench.add_argument("--profiles", type=Path, required=True)
    bench.add_argument("--stand", type=Path, required=True)
    bench.add_argument("--plan", type=Path, required=True)
    bench.add_argument("--smoke-evidence", type=Path, action="append", required=True)
    bench.add_argument("--phase", choices=("screen", "final"), required=True)
    args = parser.parse_args(argv)

    try:
        with text_file(args.output, ".jsonl").open("x", encoding="utf-8", newline="\n") as output:
            if args.command == "models":
                return list_models(output)
            if not all((args.catalog, args.inventory, args.ledger)):
                raise PerfError("paid_run_requires_catalog_inventory_and_ledger")
            pricing = rates(read_object(args.catalog))
            inventory_row, = read_rows(args.inventory)
            inventory = set(inventory_row["model_ids"])
            if inventory_row.get("phase") != "models" or inventory_row.get("status") != "ok" or not inventory:
                raise PerfError("invalid_model_inventory")
            profile_data = read_object(args.profiles)
            profiles = {profile.id: profile for profile in map(lambda value: Profile(**value), profile_data)}
            if len(profiles) != len(profile_data) or not profiles:
                raise PerfError("invalid_or_duplicate_profiles")
            with open_ledger(args.ledger, decimal_price(args.budget_usd, positive=True)) as ledger:
                with OpenAIProvider._new_client(None) as client:
                    if args.command == "smoke":
                        return smoke_models(profiles.values(), pricing, inventory, ledger, client, output)
                    return run_bench(args, profiles, pricing, inventory, ledger, client, output)
    except (PerfError, OpenAIProviderError) as error:
        print(f"Experiment stopped ({error}).")
    except (KeyError, TypeError, ValueError, OSError) as error:
        print(f"Experiment stopped (invalid_arguments_or_runtime_error/{type(error).__name__}).")
    return 1


def list_models(output):
    try:
        with OpenAIProvider._new_client(None) as client:
            response = client.models.with_raw_response.list()
            models = sorted({model.id for model in response.parse()})
    except Exception as error:
        failure = error if isinstance(error, OpenAIProviderError) else _sdk_error(error)
        save_row(output, {"phase": "models", "status": "error", "at": utc_now(),
                          "error": failure.reason, "http_status": failure.status})
        return 1
    save_row(output, {"phase": "models", "status": "ok", "at": utc_now(), "model_ids": models,
                      "http_status": response.status_code})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
