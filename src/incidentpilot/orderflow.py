"""Read-only, structured triage for one OrderFlow request path."""

import json
from functools import lru_cache
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from incidentpilot.agent import make_model

ROUTE = "GET /api/products"
Measurement = Literal[
    "pool_timeout_delta", "pool_active_peak", "pool_capacity", "request_5xx_delta",
    "request_2xx_delta", "request_2xx_mean_seconds", "product_lock_waiters_peak",
]
TraceId = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{32}$")]
Cause = Literal["connection_pool_exhaustion", "database_lock_contention"]
Outcome = Literal["diagnosed", "healthy", "insufficient_evidence"]
Profile = Literal["baseline", "candidate", "degraded"]

SYSTEM_PROMPT = (
    "You investigate one controlled local OrderFlow request path. Call the read_telemetry tool first. "
    "Use only returned observations and abstain if the cause is unclear. "
    "pool_timeout_delta counts Hikari connection acquisition timeouts. Compare pool_active_peak "
    "with pool_capacity and check request_5xx_delta for connection_pool_exhaustion. "
    "Check for product_lock_waiters_peak, slow successful requests (mean at least 1 second), "
    "and zero pool timeouts for database_lock_contention. A healthy window requires successful "
    "requests averaging under 0.5 seconds, zero 5xx, zero pool timeouts and zero lock waiters. "
    "Missing fields are unknown. Return exactly one JSON object with keys outcome, cause and evidence. "
    "outcome is diagnosed, healthy or insufficient_evidence. cause is connection_pool_exhaustion, "
    "database_lock_contention or null. evidence is a list of observed IDs in the form metric:<key> "
    "or trace:<id>. Cite the observed metrics supporting your answer. "
    "If abstaining with no citations, return an empty list. Do not propose corrective commands."
)


class Snapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    route: Literal["GET /api/products"] = ROUTE
    measurements: dict[Measurement, Annotated[float, Field(ge=0, allow_inf_nan=False)]] = Field(default_factory=dict)
    trace_ids: list[TraceId] = Field(default_factory=list, max_length=8)

    def references(self) -> set[str]:
        return {f"metric:{name}" for name in self.measurements} | {f"trace:{trace_id}" for trace_id in self.trace_ids}


class Diagnosis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Outcome
    cause: Cause | None = None
    evidence: list[Annotated[str, StringConstraints(max_length=64)]] = Field(default_factory=list, max_length=15)

    @model_validator(mode="after")
    def check_cause(self):
        if (self.outcome == "diagnosed") != (self.cause is not None):
            raise ValueError("Only a diagnosed outcome has a cause")
        return self


class Analysis(BaseModel):
    diagnosis: Diagnosis
    gate_reason: str | None = None


def observed_support(snapshot: Snapshot, diagnosis: Diagnosis) -> bool:
    metrics = snapshot.measurements
    if diagnosis.cause == "connection_pool_exhaustion":
        names = {"pool_timeout_delta", "pool_active_peak", "pool_capacity", "request_5xx_delta"}
        supported = (metrics.get("pool_timeout_delta", 0) > 0 and metrics.get("pool_capacity", 0) > 0
                     and metrics.get("pool_active_peak", 0) >= metrics["pool_capacity"]
                     and metrics.get("request_5xx_delta", 0) > 0)
    elif diagnosis.cause == "database_lock_contention":
        names = {"product_lock_waiters_peak", "request_2xx_delta", "request_2xx_mean_seconds", "pool_timeout_delta"}
        supported = (metrics.get("product_lock_waiters_peak", 0) > 0 and metrics.get("request_2xx_delta", 0) > 0
                     and metrics.get("request_2xx_mean_seconds", 0) >= 1 and metrics.get("pool_timeout_delta") == 0)
    else:
        names = {"request_2xx_delta", "request_2xx_mean_seconds", "request_5xx_delta", "pool_timeout_delta",
                 "product_lock_waiters_peak"}
        supported = (metrics.get("request_2xx_delta", 0) > 0 and metrics.get("request_2xx_mean_seconds", 1) < 0.5
                     and all(metrics.get(name) == 0 for name in (
                         "request_5xx_delta", "pool_timeout_delta", "product_lock_waiters_peak")))
    return supported and bool(set(diagnosis.evidence) & {f"metric:{name}" for name in names})


class ReadTelemetry(BaseModel):
    """Read measurements and Tempo trace IDs for the current snapshot."""

    model_config = ConfigDict(extra="forbid", title="read_telemetry")


def _observe(snapshot: Snapshot, model: Any, profile: Profile) -> tuple[Diagnosis, Snapshot, str | None]:
    bound = model.bind_tools([ReadTelemetry])
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=f"Assess {ROUTE}.")]
    returned = Snapshot()
    for _ in range(4):
        reply = bound.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            # Some Ollama models enclose the requested object in a Markdown JSON fence.
            content = str(reply.content).strip().removeprefix("```json").removesuffix("```").strip()
            try:
                return Diagnosis.model_validate(json.loads(content)), returned, None
            except ValueError:
                return Diagnosis(outcome="insufficient_evidence"), returned, "invalid_model_output"
        for call in reply.tool_calls:
            if call["name"] == "read_telemetry" and call["args"] == {}:
                returned = Snapshot() if profile == "degraded" else snapshot
                content = returned.model_dump_json()
            else:
                content = '{"error":"Only read_telemetry with no arguments is available"}'
            messages.append(ToolMessage(content=content, tool_call_id=call["id"]))
    return Diagnosis(outcome="insufficient_evidence"), returned, "tool_limit"


class ReplayState(TypedDict, total=False):
    snapshot: Snapshot
    model: Any
    profile: Profile
    returned: Snapshot
    diagnosis: Diagnosis
    gate_reason: str | None


@lru_cache(maxsize=1)
def _graph():
    from langgraph.graph import END, START, StateGraph

    def observe(state: ReplayState) -> ReplayState:
        diagnosis, returned, reason = _observe(state["snapshot"], state["model"], state["profile"])
        return {"diagnosis": diagnosis, "returned": returned, "gate_reason": reason}

    def assess(state: ReplayState) -> ReplayState:
        diagnosis = state["diagnosis"]
        returned = state["returned"]
        if state["profile"] == "baseline" or state["gate_reason"]:
            return {}
        if not set(diagnosis.evidence) <= returned.references():
            reason = "unknown_evidence_reference"
        elif diagnosis.outcome != "insufficient_evidence" and not observed_support(returned, diagnosis):
            reason = "unsupported_diagnosis"
        else:
            return {}
        return {"diagnosis": Diagnosis(outcome="insufficient_evidence"), "gate_reason": reason}

    graph = StateGraph(ReplayState)
    graph.add_node("observe", observe)
    graph.add_node("assess", assess)
    graph.add_edge(START, "observe")
    graph.add_edge("observe", "assess")
    graph.add_edge("assess", END)
    return graph.compile()


def investigate_snapshot(snapshot: Snapshot, model: Any | None = None, profile: Profile = "candidate") -> Analysis:
    state = _graph().invoke({"snapshot": snapshot, "model": make_model() if model is None else model,
                             "profile": profile})
    return Analysis(diagnosis=state["diagnosis"], gate_reason=state["gate_reason"])
