# OrderFlow replay evaluation

## Method

The evaluation covers the OrderFlow product-list request. Cases specify the expected outcome and acceptable references before a run. The graph receives only the snapshot. It has no access to case IDs, labels, split assignments, or capture-control metadata.

The baseline uses IncidentPilot's existing `qwen3:4b-instruct` model settings and four-turn read-only tool loop, with the OrderFlow schema and tool. Both profiles use the same model, prompt, output schema, and tool. The candidate adds one post-model gate that checks whether the cited observations exist and whether the measurements support the proposed outcome. A rejected outcome becomes an explicit abstention. The degraded profile runs the candidate with an empty telemetry tool response.

The held-out split is fixed in the case manifest and reported separately. Captured cases come from the controls in the lab guide. Synthetic fixtures cover additional signal levels, missing evidence, and confusing combinations whose origin is recorded in the manifest. The held-out split tests generalisation within the same request path and fault categories.

| Metric | How it is scored |
| --- | --- |
| Diagnosis | The outcome and cause match on labelled answerable cases. |
| Abstention | An explicit insufficient-evidence response on a labelled insufficient case. Invalid model output and tool-loop exhaustion count as errors. |
| Healthy | The model recognises a labelled healthy request window. |
| Evidence | Every citation exists. A diagnosis or healthy outcome requires at least one acceptable reference. A correct evidence-poor abstention may leave citations empty. |
| Median latency | Wall-clock time for one graph invocation, including the tool and model calls. |

Run both profiles and the deterministic release check from the repository root:

```sh
python -m incidentpilot.replay --output output/orderflow-deterministic.json
python -m incidentpilot.replay --profile candidate --check
python -m incidentpilot.replay --profile degraded --check
```

The regression check requires every scored outcome and citation to pass on both splits. The model double proposes from observed telemetry, including weak signals that challenge the evidence gate. Its scores measure the behavior of the replay and gate under controlled proposals.

## Deterministic release check

The 9 December 2026 run covered 27 cases, including three real captures. There were 18 development cases and nine held-out cases.

| Profile and split | Diagnosis | Abstention | Healthy | Evidence | Median latency |
| --- | --- | --- | --- | --- | --- |
| Baseline, all | 14/14 (100%) | 2/8 (25%) | 5/5 (100%) | 21/27 (77.78%) | 2.335 ms |
| Candidate, all | 14/14 (100%) | 8/8 (100%) | 5/5 (100%) | 27/27 (100%) | 2.342 ms |
| Baseline, held out | 5/5 (100%) | 0/2 (0%) | 2/2 (100%) | 7/9 (77.78%) | 2.096 ms |
| Candidate, held out | 5/5 (100%) | 2/2 (100%) | 2/2 (100%) | 9/9 (100%) | 2.246 ms |

The candidate passes the release check. Removing the tool's telemetry causes the degraded profile to miss all 14 diagnoses and all five healthy windows, so it exits `1`. [Case-by-case deterministic results](deterministic-results.json)

## Local model benchmark

The local benchmark runs the same suite with Ollama. Results include the installed model digest and settings. The CLI alternates baseline-first and candidate-first to reduce warm-up bias.

```sh
ollama pull qwen3:4b-instruct
python -m incidentpilot.replay --engine ollama --output output/orderflow-ollama.json
```

The three real cases validate capture and replay for the two controls and the healthy baseline. The suite is too small to estimate production accuracy or incident impact.
