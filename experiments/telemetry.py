"""Structured JSON/JSONL experiment telemetry and dashboard contract helpers."""

import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

SCHEMA_VERSION = "1.0"
DEFAULT_EXECUTION_MODE = "in_process_simulation"


def resolve_data_source(mode: str) -> str:
    """Map experiment execution mode to dashboard data_source ('synthetic' or 'recorded')."""
    return "synthetic" if mode == "synthetic" else "recorded"

REQUIRED_TOP_LEVEL_FIELDS = (
    "schema_version",
    "event_type",
    "run_id",
    "data_source",
    "model",
    "training_method",
    "execution_mode",
    "status",
    "round",
    "total_rounds",
    "clients_expected",
    "clients_completed",
    "clients_failed",
    "trainable_parameters",
    "metrics",
    "configuration",
)

REQUIRED_METRICS_FIELDS = (
    "training_loss",
    "validation_loss",
    "preference_accuracy",
    "original_uplink_bytes",
    "transmitted_uplink_bytes",
    "compression_ratio",
    "reduction_percent",
    "overall_sparsity_percent",
    "elapsed_seconds",
    "aggregate_error",
)

REQUIRED_CONFIGURATION_FIELDS = (
    "compression",
    "dp_enabled",
    "masking_enabled",
    "clipping_bound",
    "noise_multiplier",
    "epsilon",
    "delta",
)

FORBIDDEN_TELEMETRY_KEYS = frozenset(
    {
        "raw_prompts",
        "raw_responses",
        "prompts",
        "responses",
        "dataset",
        "training_data",
        "raw_parameters",
        "raw_delta",
        "global_parameters",
        "privacy_mask",
        "masks",
    }
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _optional_float(value: Any, name: str) -> Optional[float]:
    if value is None:
        return None
    if not _is_finite_number(value):
        raise ValueError(f"{name} must be a finite number or None, got {value!r}.")
    return float(value)


def _optional_non_negative_int(value: Any, name: str) -> Optional[int]:
    if value is None:
        return None
    if not _is_strict_int(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer or None, got {value!r}.")
    return int(value)


def compute_compression_metrics(
    original_uplink_bytes: Optional[int],
    transmitted_uplink_bytes: Optional[int],
) -> tuple[Optional[float], Optional[float]]:
    """Compute (compression_ratio, reduction_percent) only when both byte counts are valid."""
    orig = _optional_non_negative_int(original_uplink_bytes, "original_uplink_bytes")
    trans = _optional_non_negative_int(transmitted_uplink_bytes, "transmitted_uplink_bytes")
    if orig is None or trans is None or orig <= 0 or trans <= 0:
        return None, None
    ratio = round(orig / trans, 4)
    reduction = round((1.0 - (trans / orig)) * 100.0, 2)
    return ratio, reduction


def validate_event(event: Mapping[str, Any]) -> None:
    """Validate an event dict against the dashboard JSON schema contract."""
    if not isinstance(event, Mapping):
        raise ValueError("Event must be a mapping.")

    for key in event:
        if str(key) in FORBIDDEN_TELEMETRY_KEYS:
            raise ValueError(f"Forbidden sensitive telemetry field: {key!r}.")

    for field in REQUIRED_TOP_LEVEL_FIELDS:
        if field not in event:
            raise ValueError(f"Missing required top-level field: {field!r}.")

    if event["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"schema_version must be {SCHEMA_VERSION!r}, got {event['schema_version']!r}."
        )
    if not isinstance(event["event_type"], str) or not event["event_type"]:
        raise ValueError("event_type must be a non-empty string.")
    if not isinstance(event["run_id"], str) or not event["run_id"]:
        raise ValueError("run_id must be a non-empty string.")
    if not isinstance(event["data_source"], str) or not event["data_source"]:
        raise ValueError("data_source must be a non-empty string.")
    if not isinstance(event["status"], str) or not event["status"]:
        raise ValueError("status must be a non-empty string.")

    for int_field in (
        "round",
        "total_rounds",
        "clients_expected",
        "clients_completed",
        "clients_failed",
    ):
        val = event[int_field]
        if not _is_strict_int(val) or val < 0:
            raise ValueError(f"{int_field} must be a non-negative integer, got {val!r}.")

    if event["trainable_parameters"] is not None and (
        not _is_strict_int(event["trainable_parameters"])
        or event["trainable_parameters"] < 0
    ):
        raise ValueError("trainable_parameters must be a non-negative integer or None.")

    metrics = event["metrics"]
    if not isinstance(metrics, Mapping):
        raise ValueError("metrics must be a mapping.")
    for field in REQUIRED_METRICS_FIELDS:
        if field not in metrics:
            raise ValueError(f"Missing required metrics field: {field!r}.")

    for num_field in (
        "training_loss",
        "validation_loss",
        "preference_accuracy",
        "compression_ratio",
        "reduction_percent",
        "overall_sparsity_percent",
        "elapsed_seconds",
    ):
        if metrics[num_field] is not None and not _is_finite_number(metrics[num_field]):
            raise ValueError(f"metrics.{num_field} must be finite number or None.")

    for byte_field in ("original_uplink_bytes", "transmitted_uplink_bytes"):
        val = metrics[byte_field]
        if val is not None and (not _is_strict_int(val) or val < 0):
            raise ValueError(f"metrics.{byte_field} must be non-negative int or None.")

    if metrics["aggregate_error"] is not None and not isinstance(
        metrics["aggregate_error"], str
    ):
        raise ValueError("metrics.aggregate_error must be a string or None.")

    config = event["configuration"]
    if not isinstance(config, Mapping):
        raise ValueError("configuration must be a mapping.")
    for field in REQUIRED_CONFIGURATION_FIELDS:
        if field not in config:
            raise ValueError(f"Missing required configuration field: {field!r}.")
    if not isinstance(config["dp_enabled"], bool):
        raise ValueError("configuration.dp_enabled must be a boolean.")
    if not isinstance(config["masking_enabled"], bool):
        raise ValueError("configuration.masking_enabled must be a boolean.")


def build_round_event(
    *,
    run_id: str,
    round_num: int,
    total_rounds: int,
    clients_expected: int,
    clients_completed: int,
    clients_failed: int,
    status: str = "completed",
    event_type: str = "round_completed",
    data_source: str = "recorded",
    model: Optional[str] = None,
    training_method: Optional[str] = None,
    execution_mode: str = DEFAULT_EXECUTION_MODE,
    trainable_parameters: Optional[int] = None,
    training_loss: Optional[float] = None,
    validation_loss: Optional[float] = None,
    preference_accuracy: Optional[float] = None,
    original_uplink_bytes: Optional[int] = None,
    transmitted_uplink_bytes: Optional[int] = None,
    overall_sparsity_percent: Optional[float] = None,
    elapsed_seconds: Optional[float] = None,
    aggregate_error: Optional[str] = None,
    compression: Optional[str] = None,
    dp_enabled: bool = False,
    masking_enabled: bool = False,
    clipping_bound: Optional[float] = None,
    noise_multiplier: Optional[float] = None,
    epsilon: Optional[float] = None,
    delta: Optional[float] = None,
) -> Dict[str, Any]:
    """Construct and validate a dashboard-compatible telemetry event dictionary."""
    ratio, reduction = compute_compression_metrics(
        original_uplink_bytes, transmitted_uplink_bytes
    )

    event: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "event_type": event_type,
        "run_id": run_id,
        "data_source": data_source,
        "model": model,
        "training_method": training_method,
        "execution_mode": execution_mode,
        "status": status,
        "round": round_num,
        "total_rounds": total_rounds,
        "clients_expected": clients_expected,
        "clients_completed": clients_completed,
        "clients_failed": clients_failed,
        "trainable_parameters": _optional_non_negative_int(
            trainable_parameters, "trainable_parameters"
        ),
        "metrics": {
            "training_loss": _optional_float(training_loss, "training_loss"),
            "validation_loss": _optional_float(validation_loss, "validation_loss"),
            "preference_accuracy": _optional_float(
                preference_accuracy, "preference_accuracy"
            ),
            "original_uplink_bytes": _optional_non_negative_int(
                original_uplink_bytes, "original_uplink_bytes"
            ),
            "transmitted_uplink_bytes": _optional_non_negative_int(
                transmitted_uplink_bytes, "transmitted_uplink_bytes"
            ),
            "compression_ratio": ratio,
            "reduction_percent": reduction,
            "overall_sparsity_percent": _optional_float(
                overall_sparsity_percent, "overall_sparsity_percent"
            ),
            "elapsed_seconds": (
                round(float(elapsed_seconds), 4)
                if _optional_float(elapsed_seconds, "elapsed_seconds") is not None
                else None
            ),
            "aggregate_error": aggregate_error,
        },
        "configuration": {
            "compression": compression,
            "dp_enabled": bool(dp_enabled),
            "masking_enabled": bool(masking_enabled),
            "clipping_bound": _optional_float(clipping_bound, "clipping_bound"),
            "noise_multiplier": _optional_float(noise_multiplier, "noise_multiplier"),
            "epsilon": _optional_float(epsilon, "epsilon"),
            "delta": _optional_float(delta, "delta"),
        },
    }
    validate_event(event)
    return event


def write_jsonl_event(events_path: Union[str, Path], event: Mapping[str, Any]) -> Path:
    """Validate and append a single JSON event line to a JSONL file."""
    validate_event(event)
    path = Path(events_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event, allow_nan=False)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    return path


def read_jsonl_events(events_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Read all events from a JSONL file if it exists."""
    path = Path(events_path)
    if not path.is_file():
        return []
    events: List[Dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if raw_line.strip():
            events.append(json.loads(raw_line))
    return events


def write_run_summary(
    summary_path: Union[str, Path],
    *,
    run_id: str,
    status: str,
    total_rounds: int,
    clients_expected: int,
    events: Sequence[Mapping[str, Any]],
    error_message: Optional[str] = None,
) -> Path:
    """Write a readable JSON summary of an experiment run from its recorded events."""
    path = Path(summary_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    completed_rounds = sum(
        1 for e in events if e.get("event_type") == "round_completed"
    )
    failed_rounds = sum(
        1 for e in events if e.get("event_type") in ("round_failed", "run_failed")
    )
    latest_event = dict(events[-1]) if events else None

    summary: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "status": status,
        "total_rounds": total_rounds,
        "completed_rounds": completed_rounds,
        "failed_rounds": failed_rounds,
        "clients_expected": clients_expected,
        "events_recorded": len(events),
        "error_message": error_message,
        "latest_event": latest_event,
    }
    path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


def _weighted_optional_metric(
    items: Sequence[Tuple[int, Mapping[str, Any]]],
    key: str,
) -> Optional[float]:
    weighted_sum = 0.0
    total_weight = 0
    for num_examples, metrics in items:
        if key not in metrics or metrics[key] is None:
            continue
        val = metrics[key]
        if not _is_finite_number(val) or num_examples <= 0:
            continue
        weighted_sum += float(val) * num_examples
        total_weight += num_examples
    if total_weight <= 0:
        return None
    return round(weighted_sum / total_weight, 6)


def _sum_optional_int_metric_if_all_present(
    items: Sequence[Tuple[int, Mapping[str, Any]]],
    key: str,
) -> Optional[int]:
    if not items:
        return None
    total = 0
    for _, metrics in items:
        if key not in metrics or metrics[key] is None:
            return None
        val = metrics[key]
        if not _is_strict_int(val) or val < 0:
            return None
        total += int(val)
    return total


class RoundTelemetryRecorder:
    """Thread/round-safe telemetry collector that writes schema-compliant JSONL events."""

    def __init__(
        self,
        events_path: Union[str, Path],
        *,
        run_id: str,
        total_rounds: int,
        clients_expected: int,
        data_source: str = "recorded",
        model: Optional[str] = None,
        training_method: Optional[str] = None,
        execution_mode: str = DEFAULT_EXECUTION_MODE,
    ):
        self.events_path = Path(events_path)
        self.run_id = run_id
        self.total_rounds = total_rounds
        self.clients_expected = clients_expected
        self.data_source = data_source
        self.model = model
        self.training_method = training_method
        self.execution_mode = execution_mode
        self._round_start_times: Dict[int, float] = {}
        self._pending_rounds: Dict[int, Dict[str, Any]] = {}

    def start_round(self, server_round: int) -> None:
        self._round_start_times.setdefault(server_round, time.perf_counter())

    def _elapsed_for_round(self, server_round: int) -> float:
        start = self._round_start_times.get(server_round)
        if start is None:
            return 0.0
        return max(0.0, time.perf_counter() - start)

    def record_fit_aborted(
        self,
        *,
        server_round: int,
        clients_completed: int,
        clients_failed: int,
        trainable_parameters: Optional[int],
        error_message: str,
    ) -> None:
        """Record a failed/aborted round immediately without throwing."""
        try:
            event = build_round_event(
                run_id=self.run_id,
                round_num=server_round,
                total_rounds=self.total_rounds,
                clients_expected=self.clients_expected,
                clients_completed=clients_completed,
                clients_failed=clients_failed,
                status="failed",
                event_type="round_failed",
                data_source=self.data_source,
                model=self.model,
                training_method=self.training_method,
                execution_mode=self.execution_mode,
                trainable_parameters=trainable_parameters,
                elapsed_seconds=self._elapsed_for_round(server_round),
                aggregate_error=error_message,
            )
            write_jsonl_event(self.events_path, event)
        except Exception as exc:
            print(f"[TELEMETRY WARNING] Failed to write round_failed event: {exc}")

    def record_fit_success(
        self,
        *,
        server_round: int,
        clients_completed: int,
        clients_failed: int,
        trainable_parameters: Optional[int],
        valid_fit_metrics: Sequence[Tuple[int, Mapping[str, Any]]],
    ) -> None:
        """Buffer fit metrics for the round until evaluation completes."""
        self.start_round(server_round)
        self._pending_rounds[server_round] = {
            "clients_completed": clients_completed,
            "clients_failed": clients_failed,
            "trainable_parameters": trainable_parameters,
            "training_loss": _weighted_optional_metric(valid_fit_metrics, "loss"),
            "preference_accuracy": _weighted_optional_metric(
                valid_fit_metrics, "preference_accuracy"
            ),
            "original_uplink_bytes": _sum_optional_int_metric_if_all_present(
                valid_fit_metrics, "original_uplink_bytes"
            ),
            "transmitted_uplink_bytes": _sum_optional_int_metric_if_all_present(
                valid_fit_metrics, "transmitted_uplink_bytes"
            ),
            "overall_sparsity_percent": _weighted_optional_metric(
                valid_fit_metrics, "overall_sparsity_percent"
            ),
        }

    def record_evaluate_result(
        self,
        *,
        server_round: int,
        validation_loss: Optional[float],
        eval_metrics: Sequence[Tuple[int, Mapping[str, Any]]],
    ) -> None:
        """Finalize and write a round_completed event with evaluation metrics."""
        pending = self._pending_rounds.pop(server_round, None)
        if pending is None:
            return

        pref_acc = pending["preference_accuracy"]
        if pref_acc is None:
            pref_acc = _weighted_optional_metric(eval_metrics, "preference_accuracy")

        try:
            event = build_round_event(
                run_id=self.run_id,
                round_num=server_round,
                total_rounds=self.total_rounds,
                clients_expected=self.clients_expected,
                clients_completed=pending["clients_completed"],
                clients_failed=pending["clients_failed"],
                status="completed",
                event_type="round_completed",
                data_source=self.data_source,
                model=self.model,
                training_method=self.training_method,
                execution_mode=self.execution_mode,
                trainable_parameters=pending["trainable_parameters"],
                training_loss=pending["training_loss"],
                validation_loss=validation_loss,
                preference_accuracy=pref_acc,
                original_uplink_bytes=pending["original_uplink_bytes"],
                transmitted_uplink_bytes=pending["transmitted_uplink_bytes"],
                overall_sparsity_percent=pending["overall_sparsity_percent"],
                elapsed_seconds=self._elapsed_for_round(server_round),
                aggregate_error=None,
            )
            write_jsonl_event(self.events_path, event)
        except Exception as exc:
            print(f"[TELEMETRY WARNING] Failed to write round_completed event: {exc}")

    def flush_pending(self) -> None:
        """Write any buffered rounds that did not run an evaluation phase."""
        for server_round in sorted(list(self._pending_rounds.keys())):
            self.record_evaluate_result(
                server_round=server_round,
                validation_loss=None,
                eval_metrics=[],
            )
