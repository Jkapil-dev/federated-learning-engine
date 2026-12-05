# Member 1: Structured Experiment Telemetry and Dashboard Integration

**Branch:** `member1/orchestration-reliability`  
**Scope:** Task 4 — Dashboard-Compatible JSON/JSONL Telemetry and Run Summaries  

---

## 1. JSON Contract (`schema_version = "1.0"`)

Every event in `outputs/<experiment_id>/telemetry/events.jsonl` conforms to the dashboard JSON contract:

- **Top-level fields:** `schema_version`, `event_type`, `run_id`, `data_source`, `model`, `training_method`, `execution_mode`, `status`, `round`, `total_rounds`, `clients_expected`, `clients_completed`, `clients_failed`, `trainable_parameters`, `metrics`, `configuration`.
- **`metrics` fields:** `training_loss`, `validation_loss`, `preference_accuracy`, `original_uplink_bytes`, `transmitted_uplink_bytes`, `compression_ratio`, `reduction_percent`, `overall_sparsity_percent`, `elapsed_seconds`, `aggregate_error`.
- **`configuration` fields:** `compression`, `dp_enabled`, `masking_enabled`, `clipping_bound`, `noise_multiplier`, `epsilon`, `delta`.

Unavailable metrics are always emitted as JSON `null` (never fabricated zeros or placeholder estimates).

---

## 2. Public Telemetry Interfaces

Implemented in [`experiments/telemetry.py`](../experiments/telemetry.py):

- `build_round_event(...) -> Dict[str, Any]`: Constructs and validates a schema-compliant event dictionary, computing `compression_ratio` and `reduction_percent` only when both `original_uplink_bytes` and `transmitted_uplink_bytes` are positive integers.
- `validate_event(event) -> None`: Validates required keys, types, finite numeric values, and rejects forbidden sensitive keys (`raw_prompts`, `raw_responses`, `raw_delta`, `privacy_mask`, etc.).
- `write_jsonl_event(events_path, event) -> Path`: Validates and appends a single JSON line (`allow_nan=False`) to `events.jsonl`.
- `read_jsonl_events(events_path) -> List[Dict[str, Any]]`: Parses recorded JSONL events.
- `write_run_summary(summary_path, ...) -> Path`: Writes `summary.json` summarizing `status`, `completed_rounds`, `failed_rounds`, `events_recorded`, `error_message`, and `latest_event`.
- `RoundTelemetryRecorder`: Decoupled round lifecycle recorder used by `FederatedCoordinator` (`start_round`, `record_fit_success`, `record_fit_aborted`, `record_evaluate_result`, `flush_pending`).

---

## 3. Event Lifecycle & Metric Sources

1. `experiments/runner.py` creates `outputs/<experiment_id>/telemetry/` and passes `telemetry-dir` and `num-clients` via `flwr run --run-config`.
2. `server/server_app.py` initializes `RoundTelemetryRecorder` when `telemetry-dir` is configured.
3. For each round:
   - `FederatedCoordinator.configure_fit` starts the round wall-clock timer.
   - `FederatedCoordinator.aggregate_fit` records either `round_failed` (on abort) or buffers `training_loss` (sample-weighted average of client `loss`), `clients_completed`, `clients_failed`, `trainable_parameters`, and optional communication metrics.
   - `FederatedCoordinator.aggregate_evaluate` finalizes and appends the `round_completed` event with `validation_loss` and `elapsed_seconds`.
4. After `flwr run` exits, `experiments/runner.py` reads `events.jsonl`, appends a `run_failed` event if the subprocess failed without a recorded failure event, and writes `telemetry/summary.json`.

Telemetry write errors are caught and logged as warnings so they never corrupt `self.global_parameters` or crash aggregation.

---

## 4. Communication Measurement & Privacy-Safe Rules

- **No fabricated bytes:** `original_uplink_bytes`, `transmitted_uplink_bytes`, `compression_ratio`, `reduction_percent`, and `overall_sparsity_percent` remain `null` unless all valid clients explicitly report actual measurements in `fit_res.metrics`.
- **Privacy flags:** `dp_enabled` and `masking_enabled` default to `false` and `clipping_bound`, `noise_multiplier`, `epsilon`, `delta` remain `null` unless Member 3's implementation supplies confirmed runtime values.
- **Forbidden fields:** Raw prompts, responses, training records, raw parameter updates, and privacy masks are never logged and are rejected by `validate_event`.

---

## 5. Actual Sample Output (`task4_tel_2rounds`, Round 2)

```json
{
  "schema_version": "1.0",
  "event_type": "round_completed",
  "run_id": "task4_tel_2rounds",
  "data_source": "recorded",
  "model": "TinyTextModel",
  "training_method": "synthetic_sgd",
  "execution_mode": "flower_simulation",
  "status": "completed",
  "round": 2,
  "total_rounds": 2,
  "clients_expected": 2,
  "clients_completed": 2,
  "clients_failed": 0,
  "trainable_parameters": 153,
  "metrics": {
    "training_loss": 1.835201,
    "validation_loss": 1.9300141632556915,
    "preference_accuracy": null,
    "original_uplink_bytes": null,
    "transmitted_uplink_bytes": null,
    "compression_ratio": null,
    "reduction_percent": null,
    "overall_sparsity_percent": null,
    "elapsed_seconds": 0.2132,
    "aggregate_error": null
  },
  "configuration": {
    "compression": null,
    "dp_enabled": false,
    "masking_enabled": false,
    "clipping_bound": null,
    "noise_multiplier": null,
    "epsilon": null,
    "delta": null
  }
}
```

---

## 6. Test & Integration Results

- **Unit tests:** `.venv/bin/python -m pytest tests/ -v` → **80 passed, 3 warnings in 5.33s**.
- **1-round integration (`task4_tel_1round`):** Exit code `0`, 1 `round_completed` event (`training_loss: 2.103076`, `validation_loss: 2.2076077461242676`), `summary.json` status `"completed"`.
- **2-round integration (`task4_tel_2rounds`):** Exit code `0`, 2 `round_completed` events (`training_loss`: `2.103076 -> 1.835201`, `validation_loss`: `2.207608 -> 1.930014`), `summary.json` status `"completed"`, `events_recorded: 2`.
