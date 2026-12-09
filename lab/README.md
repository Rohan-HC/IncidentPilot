# OrderFlow incident demo

Run this from the IncidentPilot repository root with Python 3.12 and the graph extra installed. The published case works offline.

```sh
python -m pip install -e '.[graph]'
python -m incidentpilot.replay --case captured-pool --profile candidate
python -m incidentpilot.replay --profile degraded --check
```

The recorded failure reached three active connections out of three. Hikari recorded 10 acquisition timeouts and Prometheus counted six 5xx responses on `GET /api/products`. Tempo confirmed six server traces. The candidate returned `connection_pool_exhaustion` and cited `metric:pool_timeout_delta`. The degraded replay removes the telemetry from the agent's read tool, prints `Release check: FAIL`, and exits `1`.

To try the same case with Ollama running locally:

```sh
ollama pull qwen3:4b-instruct
python -m incidentpilot.replay --case captured-pool --profile candidate --engine ollama
```

`POST /orderflow/analyze` takes the `snapshot` object from a case. Its `diagnosis` and `gate_reason` fields expose the same candidate graph. Analysis is read-only. The simulated approval and execution demo is in the main README.

## Capture fresh evidence

Use a disposable, empty local OrderFlow checkout with Docker Desktop or Docker Engine and Compose v2.24.4 or later. The override uses a dedicated Compose project, a separate application image, and loopback ports for the application, Prometheus, and Tempo. The dependency services run on the private Compose network.

```powershell
git clone https://github.com/Rohan-HC/orderflow.git ../orderflow
git -C ../orderflow checkout b33833663fc2a522bb90086279baf51a102b199f
$env:JWT_SECRET = [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')
docker compose -p incidentpilot-lab -f ../orderflow/compose.yaml -f lab/orderflow.compose.yaml up -d --build app prometheus tempo
curl.exe -fsS http://127.0.0.1:18080/actuator/health
```

Wait for the health endpoint to report `UP`. Run the controls in sequence so their measurement windows are independent.

```sh
python lab/capture_orderflow.py --orderflow ../orderflow --control healthy --id local-healthy --split development --output output/orderflow-healthy.json
python lab/capture_orderflow.py --orderflow ../orderflow --control pool --id local-pool --split development --output output/orderflow-pool.json
python lab/capture_orderflow.py --orderflow ../orderflow --control lock --id local-lock --split held_out --output output/orderflow-lock.json
python -m incidentpilot.replay --cases output/orderflow-pool.json --case local-pool --profile candidate
```

| Control | Test |
| --- | --- |
| Healthy | One request against an idle stack after warm-up. |
| Pool exhaustion | Eight simultaneous requests during a 14-second table lock. Hikari has three connections and a two-second acquisition timeout. |
| Lock contention | One request during the same table lock, leaving spare pool capacity. The request succeeds after the transaction rolls back. |

During pool exhaustion, OrderFlow's secured error dispatch can return 401 to the client after a request failed with 500 inside the application. The capture requires the original route's 5xx counter and a Hikari acquisition timeout to corroborate failed probes.

The collector keeps route-level counter deltas, the mean successful request latency, peak active connections, pool capacity, the peak waiter count from `pg_locks`, and trace IDs whose server spans it verified in Tempo. It sends only GET probes, runs a bounded lab lock transaction for the two failures, and records numeric aggregates and IDs. HTTP bodies, trace bodies, logs, credentials, and SQL row contents are excluded from the case files. The collector records the source revision and UTC window. For a fresh ID, retrieve the corresponding trace from the same Tempo instance via `GET /api/v2/traces/<trace_id>` on port `13200`. [Tempo HTTP API](https://grafana.com/docs/tempo/latest/api_docs/)

Stop the lab after the demo with `docker compose -p incidentpilot-lab -f ../orderflow/compose.yaml -f lab/orderflow.compose.yaml stop`.
