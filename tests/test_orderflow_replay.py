from langchain_core.messages import AIMessage
from fastapi.testclient import TestClient

from incidentpilot.api import create_app
from incidentpilot.orderflow import Snapshot, investigate_snapshot
from incidentpilot.replay import ReplayModel, evaluate, load_cases, release_passed


def test_candidate_rejects_a_plausible_cause_without_decisive_evidence():
    class OverconfidentModel:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            if len(messages) == 2:
                return AIMessage(content="", tool_calls=[{
                    "name": "read_telemetry", "args": {}, "id": "read",
                }])
            return AIMessage(content=(
                '{"outcome":"diagnosed","cause":"connection_pool_exhaustion",'
                '"evidence":["metric:pool_timeout_delta"]}'
            ))

    snapshot = Snapshot(measurements={"pool_timeout_delta": 2})
    baseline = investigate_snapshot(snapshot, OverconfidentModel(), "baseline")
    candidate = investigate_snapshot(snapshot, OverconfidentModel(), "candidate")
    assert baseline.diagnosis.outcome == "diagnosed"
    assert candidate.diagnosis.outcome == "insufficient_evidence"
    assert candidate.gate_reason == "unsupported_diagnosis"


def test_release_gate_exercises_the_graph_and_rejects_a_broken_tool():
    cases = load_cases()
    assert 20 <= len(cases) <= 30
    report = evaluate(cases, ("baseline", "candidate", "degraded"))
    assert release_passed(report, "candidate")
    assert not release_passed(report, "degraded")
    held_out = report["profiles"]["candidate"]["held_out"]
    assert held_out["diagnosis"]["total"] > 0
    assert held_out["abstention"]["total"] > 0
    assert held_out["evidence"]["correct"] == held_out["evidence"]["total"]


def test_api_accepts_only_bounded_replay_telemetry(tmp_path):
    client = TestClient(create_app(ReplayModel(), tmp_path / "approval.db"))
    case = next(case for case in load_cases() if case.expected.outcome == "diagnosed")
    response = client.post("/orderflow/analyze", json=case.snapshot.model_dump())
    assert response.status_code == 200
    assert response.json()["diagnosis"]["cause"] == case.expected.cause
    assert client.post("/orderflow/analyze", json={"measurements": {"email": "example"}}).status_code == 422
