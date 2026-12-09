"""Replay labelled OrderFlow telemetry through the same graph used by the API."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import httpx
from langchain_core.messages import AIMessage, ToolMessage
from ollama import Client, ResponseError
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from incidentpilot.agent import make_model
from incidentpilot.orderflow import Analysis, Diagnosis, Profile, Snapshot, SYSTEM_PROMPT, investigate_snapshot

DEFAULT_CASES = Path("eval/orderflow/cases.json")


class Capture(BaseModel):
    model_config = ConfigDict(extra="forbid")

    orderflow_revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    started_at: datetime
    window_seconds: float = Field(gt=0, le=90)
    control: Literal["healthy", "pool", "lock"]


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9-]{1,64}$")
    split: Literal["development", "held_out"]
    source: Literal["synthetic", "captured"]
    snapshot: Snapshot
    expected: Diagnosis
    capture: Capture | None = None

    @model_validator(mode="after")
    def validate_gold(self):
        if not set(self.expected.evidence) <= self.snapshot.references():
            raise ValueError("Gold references must be present in the snapshot")
        if self.expected.outcome != "insufficient_evidence" and not self.expected.evidence:
            raise ValueError("A diagnosis or healthy case must have acceptable evidence")
        if (self.capture is not None) != (self.source == "captured"):
            raise ValueError("Captured cases must document collection provenance")
        return self


def load_cases(path: Path = DEFAULT_CASES) -> list[Case]:
    cases = TypeAdapter(list[Case]).validate_json(path.read_bytes())
    if not cases or len({case.id for case in cases}) != len(cases):
        raise ValueError("The case set must have unique IDs")
    return cases


class ReplayModel:
    """A deterministic model double that proposes from tool data without reading the labels."""

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if not isinstance(messages[-1], ToolMessage):
            return AIMessage(content="", tool_calls=[{"name": "read_telemetry", "args": {}, "id": "read"}])
        metrics = Snapshot.model_validate_json(messages[-1].content).measurements
        if metrics.get("pool_timeout_delta", 0) > 0:
            diagnosis = Diagnosis(outcome="diagnosed", cause="connection_pool_exhaustion",
                                  evidence=["metric:pool_timeout_delta"])
        elif metrics.get("request_2xx_mean_seconds", 0) >= 1:
            diagnosis = Diagnosis(outcome="diagnosed", cause="database_lock_contention",
                                  evidence=["metric:request_2xx_mean_seconds"])
        elif metrics.get("request_2xx_delta", 0) > 0 and metrics.get("request_2xx_mean_seconds", 1) < 0.5:
            diagnosis = Diagnosis(outcome="healthy", evidence=["metric:request_2xx_mean_seconds"])
        else:
            diagnosis = Diagnosis(outcome="insufficient_evidence")
        return AIMessage(content=diagnosis.model_dump_json())


def _score(case: Case, analysis: Analysis, latency: float) -> dict[str, Any]:
    actual, expected = analysis.diagnosis, case.expected
    references = set(actual.evidence)
    evidence_valid = references <= case.snapshot.references()
    if expected.outcome != "insufficient_evidence" or actual.outcome != "insufficient_evidence":
        evidence_valid = evidence_valid and bool(references & set(expected.evidence))
    operational = analysis.gate_reason not in {"invalid_model_output", "tool_limit"}
    return {
        "id": case.id, "split": case.split, "source": case.source,
        "expected": expected.model_dump(), "actual": actual.model_dump(),
        "gate_reason": analysis.gate_reason,
        "correct": operational and (actual.outcome, actual.cause) == (expected.outcome, expected.cause),
        "valid_evidence": operational and evidence_valid, "latency_ms": round(latency * 1000, 3),
    }


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def count(items, key):
        correct = sum(item[key] for item in items)
        total = len(items)
        return {"correct": correct, "total": total, "percent": round(100 * correct / total, 2) if total else None}

    return {
        "diagnosis": count([row for row in rows if row["expected"]["outcome"] == "diagnosed"], "correct"),
        "abstention": count([row for row in rows if row["expected"]["outcome"] == "insufficient_evidence"], "correct"),
        "healthy": count([row for row in rows if row["expected"]["outcome"] == "healthy"], "correct"),
        "evidence": count(rows, "valid_evidence"),
        "median_latency_ms": round(statistics.median(row["latency_ms"] for row in rows), 3) if rows else None,
        "cases": len(rows),
    }


def evaluate(cases: list[Case], profiles: tuple[Profile, ...], model: Any | None = None) -> dict[str, Any]:
    model = ReplayModel() if model is None else model
    results = {profile: [] for profile in profiles}
    for index, case in enumerate(cases):
        # Alternate which configuration runs first to reduce model warm-up bias.
        order = profiles if index % 2 == 0 else profiles[::-1]
        for profile in order:
            start = perf_counter()
            analysis = investigate_snapshot(case.snapshot, model, profile)
            results[profile].append(_score(case, analysis, perf_counter() - start))
    return {"profiles": {profile: {
        "all": _summary(rows),
        "development": _summary([row for row in rows if row["split"] == "development"]),
        "held_out": _summary([row for row in rows if row["split"] == "held_out"]),
        "captured": _summary([row for row in rows if row["source"] == "captured"]),
        "cases": rows,
    } for profile, rows in results.items()}}


def release_passed(report: dict[str, Any], profile: str) -> bool:
    scores = report["profiles"][profile]
    return all(
        scores[split][key]["total"] > 0 and scores[split][key]["correct"] == scores[split][key]["total"]
        for split in ("development", "held_out") for key in ("diagnosis", "abstention", "healthy", "evidence")
    )


def _ollama_metadata(model) -> dict[str, Any]:
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    if "://" not in host:
        host = f"http://{host}"
    response = httpx.get(f"{host.rstrip('/')}/api/version", timeout=10, trust_env=False)
    response.raise_for_status()
    listed = next((item for item in Client(host=host, timeout=10).list().models if item.model == model.model), None)
    if listed is None:
        raise ValueError(f"Model {model.model} is not installed in Ollama")
    return {
        "ollama_version": response.json()["version"], "model": model.model, "model_digest": listed.digest,
        "settings": {key: getattr(model, key) for key in (
            "temperature", "reasoning", "num_predict", "seed", "num_ctx", "top_k", "top_p", "keep_alive",
        )},
        "platform": platform.system(), "python_version": platform.python_version(),
        "packages": {name: version(name) for name in ("langchain-ollama", "langgraph", "ollama")},
        "latency": "wall-clock per LangGraph invocation, including tool and model calls",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--case", help="Run one case by ID and print its telemetry and outcomes")
    parser.add_argument("--split", choices=("development", "held_out"))
    parser.add_argument("--profile", choices=("baseline", "candidate", "degraded"), action="append")
    parser.add_argument("--engine", choices=("deterministic", "ollama"), default="deterministic")
    parser.add_argument("--check", action="store_true", help="Require perfect deterministic regression scores")
    parser.add_argument("--output", type=Path, help="Write the complete JSON report")
    args = parser.parse_args()
    profiles = tuple(dict.fromkeys(args.profile or ("baseline", "candidate")))
    if args.check and (args.engine != "deterministic" or args.case or args.split or len(profiles) != 1):
        parser.error("--check requires the full deterministic replay and exactly one --profile")
    try:
        cases = load_cases(args.cases)
        if args.check and not 20 <= len(cases) <= 30:
            raise ValueError("Release checks require 20–30 labelled cases")
        selected = [case for case in cases if (not args.case or case.id == args.case)
                    and (not args.split or case.split == args.split)]
        if not selected:
            raise ValueError("No matching replay cases")
        model = make_model() if args.engine == "ollama" else None
        metadata = _ollama_metadata(model) if model else {}
        report = evaluate(selected, profiles, model)
        dataset_text = args.cases.read_text(encoding="utf-8")  # Normalize checkout line endings.
        report.update(engine=args.engine, metadata=metadata, generated_at=datetime.now(timezone.utc).isoformat(),
                      dataset_sha256=hashlib.sha256(dataset_text.encode()).hexdigest(),
                      prompt_sha256=hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest())
        passed = release_passed(report, profiles[0]) if args.check else None
        if passed is not None:
            report["release_check_passed"] = passed
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, httpx.HTTPError, ResponseError) as error:
        print(f"Replay error: {error}", file=sys.stderr)
        return 2

    print("Profile / subset | Diagnosis | Abstention | Healthy | Evidence | Median latency (ms)")
    print("--- | --- | --- | --- | --- | ---")
    for profile, result in report["profiles"].items():
        for split in ("all", "development", "held_out", "captured"):
            row = result[split]
            if not row["cases"]:
                continue
            cells = [f"{m['correct']}/{m['total']} ({m['percent']:g}%)" if m["total"] else "-"
                     for m in (row[key] for key in ("diagnosis", "abstention", "healthy", "evidence"))]
            print(" | ".join([f"{profile} / {split}", *cells, str(row["median_latency_ms"])]))
    if args.case:
        print(selected[0].snapshot.model_dump_json(indent=2))
        for profile in profiles:
            print(f"{profile}: {json.dumps(report['profiles'][profile]['cases'][0]['actual'])}")
    if passed is not None:
        print(f"Release check: {'PASS' if passed else 'FAIL'}")
    return 1 if passed is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
