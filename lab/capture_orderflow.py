"""Drive one controlled test against the dedicated Compose project and save one labelled case."""

import argparse
import base64
import math
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import httpx

from incidentpilot.orderflow import Diagnosis, Snapshot
from incidentpilot.replay import Capture, Case

APP = "http://127.0.0.1:18080"
PROMETHEUS = "http://127.0.0.1:19090"
TEMPO = "http://127.0.0.1:13200"
ROUTE_LABELS = 'job="orderflow",uri="/api/products",method="GET"'
JOB = '{job="orderflow"}'
COUNTERS = {
    "pool_timeout_delta": f"sum(hikaricp_connections_timeout_total{JOB})",
    "request_2xx_delta": f'sum(http_server_requests_seconds_count{{{ROUTE_LABELS},status=~"2.."}})',
    "request_5xx_delta": f'sum(http_server_requests_seconds_count{{{ROUTE_LABELS},status=~"5.."}})',
    "request_2xx_total_seconds": f'sum(http_server_requests_seconds_sum{{{ROUTE_LABELS},status=~"2.."}})',
}
GOLD = {
    "healthy": ("healthy", None, ["request_2xx_mean_seconds", "request_2xx_delta"]),
    "pool": ("diagnosed", "connection_pool_exhaustion", ["pool_timeout_delta", "pool_active_peak", "request_5xx_delta"]),
    "lock": ("diagnosed", "database_lock_contention", ["product_lock_waiters_peak", "request_2xx_mean_seconds"]),
}


def _run(command: list[str]) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True, timeout=10).stdout.strip()


def _sql(compose: list[str], statement: str) -> str:
    return _run([*compose, "-c", statement])


def _query(client: httpx.Client, query: str, at: float, *, absent_zero: bool = False) -> float:
    response = client.get(f"{PROMETHEUS}/api/v1/query", params={"query": query, "time": at}, timeout=5)
    response.raise_for_status()
    values = response.json()["data"]["result"]
    if not values and absent_zero:
        return 0.0
    if len(values) != 1:
        raise ValueError(f"Expected one Prometheus series for {query}")
    return float(values[0]["value"][1])


def _counters(client: httpx.Client, at: float) -> dict[str, float]:
    if _query(client, f"up{JOB}", at) != 1:
        raise ValueError("OrderFlow's Prometheus target is down")
    return {name: _query(client, query, at, absent_zero=name == "request_5xx_delta")
            for name, query in COUNTERS.items()}


def _probe(client: httpx.Client) -> tuple[str, int]:
    trace_id = uuid4().hex
    headers = {"traceparent": f"00-{trace_id}-{uuid4().hex[:16]}-01"}
    with client.stream("GET", f"{APP}/api/products", headers=headers, timeout=22) as response:
        return trace_id, response.status_code


def _trace_ids(client: httpx.Client, ids: list[str]) -> list[str]:
    pending = set(ids)
    deadline = time.monotonic() + 20
    while pending and time.monotonic() < deadline:
        for trace_id in sorted(pending):
            response = client.get(f"{TEMPO}/api/v2/traces/{trace_id}", timeout=5)
            if response.status_code == 404:
                continue
            response.raise_for_status()
            payload = response.json()["trace"]
            batches = payload.get("batches", payload.get("resourceSpans", []))
            encoded_id = base64.b64encode(bytes.fromhex(trace_id)).decode("ascii")
            if any(
                span.get("traceId") in (trace_id, encoded_id) and span.get("kind") in (2, "SPAN_KIND_SERVER")
                for batch in batches for scope in batch.get("scopeSpans", []) for span in scope.get("spans", [])
            ):
                pending.remove(trace_id)
        if pending:
            time.sleep(1)
    return [trace_id for trace_id in ids if trace_id not in pending]


def _exercise(client: httpx.Client, compose: list[str], control: str) -> tuple[list[str], int]:
    lock_sql = "BEGIN; LOCK TABLE products IN ACCESS EXCLUSIVE MODE; SELECT pg_sleep(14); ROLLBACK;"
    lock = None
    waiters = 0
    try:
        if control != "healthy":
            lock = subprocess.Popen([*compose, "-c", lock_sql], stdout=subprocess.DEVNULL)
            for _ in range(10):
                if _sql(compose, "SELECT count(*) FROM pg_locks WHERE relation='products'::regclass "
                        "AND mode='AccessExclusiveLock' AND granted") == "1":
                    break
                time.sleep(0.25)
            else:
                raise ValueError("The test transaction did not acquire the product lock")
        workers = {"healthy": 1, "pool": 8, "lock": 1}[control]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            requests = [executor.submit(_probe, client) for _ in range(workers)]
            while not all(request.done() for request in requests):
                waiters = max(waiters, int(_sql(compose, "SELECT count(*) FROM pg_locks "
                                                "WHERE relation='products'::regclass AND NOT granted")))
                time.sleep(0.5)
            probes = [request.result() for request in requests]
    finally:
        # The server-side transaction rolls back after 14 seconds even if this process is interrupted.
        if lock is not None and lock.wait(timeout=20) != 0:
            raise ValueError("The controlled lock transaction failed")
    if control == "pool":
        # OrderFlow can replace an original 500 with 401 on its secured /error dispatch.
        ids = [trace_id for trace_id, status in probes if status // 100 == 5 or status == 401]
    else:
        ids = [trace_id for trace_id, status in probes if status // 100 == 2]
    if not ids or (control == "lock" and waiters == 0) or (control == "healthy" and waiters):
        statuses = sorted(status for _, status in probes)
        raise ValueError(f"The {control} control did not reproduce: HTTP statuses {statuses}, peak lock waiters {waiters}")
    return ids, waiters


def capture(args) -> Case:
    orderflow = args.orderflow.resolve()
    revision = _run(["git", "-C", str(orderflow), "rev-parse", "HEAD"])
    if _run(["git", "-C", str(orderflow), "status", "--porcelain", "--untracked-files=no"]):
        raise ValueError("Use a clean OrderFlow checkout for reproducible provenance")
    overlay = Path(__file__).with_name("orderflow.compose.yaml")
    compose = ["docker", "compose", "-p", "incidentpilot-lab", "-f", str(orderflow / "compose.yaml"),
               "-f", str(overlay), "exec", "-T", "postgres", "psql", "-XAt", "-v", "ON_ERROR_STOP=1",
               "-U", "orderflow", "-d", "orderflow"]
    if _sql(compose, "SELECT count(*) FROM products") != "0":
        raise ValueError("Capture requires the dedicated lab's empty products table")
    with httpx.Client(trust_env=False) as client:
        if _probe(client)[1] != 200:
            raise ValueError("OrderFlow did not return 200 for the warm-up request")
        time.sleep(6)  # OrderFlow scrapes every five seconds.
        start = time.time()
        before = _counters(client, start)
        process_started = _query(client, f"process_start_time_seconds{JOB}", start)
        ids, waiters = _exercise(client, compose, args.control)
        time.sleep(6)
        end = time.time()
        after = _counters(client, end)
        if _query(client, f"process_start_time_seconds{JOB}", end) != process_started:
            raise ValueError("OrderFlow restarted inside the capture window")
        deltas = {name: after[name] - before[name] for name in COUNTERS}
        if min(deltas.values()) < 0:
            raise ValueError("A Prometheus counter reset inside the capture window")
        if args.control == "pool" and (deltas["request_5xx_delta"] < len(ids) or deltas["pool_timeout_delta"] == 0):
            raise ValueError("Prometheus did not corroborate the failed pool probes with route 5xx and Hikari timeouts")
        elapsed = end - start
        window = math.ceil(elapsed)
        elapsed_success = deltas.pop("request_2xx_total_seconds")
        if deltas["request_2xx_delta"]:
            deltas["request_2xx_mean_seconds"] = elapsed_success / deltas["request_2xx_delta"]
        measurements = dict(deltas, product_lock_waiters_peak=waiters,
                            pool_active_peak=_query(client, f"max_over_time(hikaricp_connections_active{JOB}[{window}s])", end),
                            pool_capacity=_query(client, f"hikaricp_connections_max{JOB}", end))
        trace_ids = _trace_ids(client, ids)
        if not trace_ids:
            raise ValueError("Tempo did not confirm a server span for any matching probe")
    outcome, cause, keys = GOLD[args.control]
    return Case(
        id=args.id, split=args.split, source="captured", snapshot=Snapshot(measurements=measurements, trace_ids=trace_ids),
        expected=Diagnosis(outcome=outcome, cause=cause, evidence=[f"metric:{key}" for key in keys]
                           + [f"trace:{trace_id}" for trace_id in trace_ids]),
        capture=Capture(orderflow_revision=revision, started_at=datetime.fromtimestamp(start, timezone.utc),
                        window_seconds=round(elapsed, 3), control=args.control),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orderflow", type=Path, required=True)
    parser.add_argument("--control", choices=GOLD, required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--split", choices=("development", "held_out"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="New case-set JSON file with one captured case")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output file")
    try:
        case = capture(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(f"[\n{case.model_dump_json(indent=2)}\n]\n")
    except (ValueError, OSError, httpx.HTTPError, subprocess.SubprocessError) as error:
        parser.exit(2, f"Capture failed: {error}\n")
    print(f"Captured {case.id} with {len(case.snapshot.trace_ids)} verified Tempo trace IDs")


if __name__ == "__main__":
    main()
