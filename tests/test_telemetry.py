import json
import subprocess

import numpy as np
import pytest

from experiments.config import ExperimentConfig
from experiments.runner import run_experiment
from experiments.telemetry import (
    DEFAULT_EXECUTION_MODE,
    REQUIRED_CONFIGURATION_FIELDS,
    REQUIRED_METRICS_FIELDS,
    REQUIRED_TOP_LEVEL_FIELDS,
    RoundTelemetryRecorder,
    SCHEMA_VERSION,
    build_round_event,
    compute_compression_metrics,
    read_jsonl_events,
    resolve_data_source,
    validate_event,
    write_jsonl_event,
    write_run_summary,
)


def test_event_construction_and_schema_version():
    event = build_round_event(
        run_id="run_001",
        round_num=1,
        total_rounds=3,
        clients_expected=2,
        clients_completed=2,
        clients_failed=0,
        model="TinyTextModel",
        training_method="synthetic_sgd",
        trainable_parameters=153,
        training_loss=1.25,
        validation_loss=1.10,
        elapsed_seconds=2.5,
    )
    assert event["schema_version"] == SCHEMA_VERSION == "1.0"
    assert event["event_type"] == "round_completed"
    assert event["status"] == "completed"
    for field in REQUIRED_TOP_LEVEL_FIELDS:
        assert field in event
    for field in REQUIRED_METRICS_FIELDS:
        assert field in event["metrics"]
    for field in REQUIRED_CONFIGURATION_FIELDS:
        assert field in event["configuration"]


def test_null_handling_for_unavailable_metrics():
    event = build_round_event(
        run_id="run_nulls",
        round_num=1,
        total_rounds=1,
        clients_expected=2,
        clients_completed=2,
        clients_failed=0,
    )
    assert event["model"] is None
    assert event["training_method"] is None
    assert event["trainable_parameters"] is None
    assert event["metrics"]["training_loss"] is None
    assert event["metrics"]["validation_loss"] is None
    assert event["metrics"]["preference_accuracy"] is None
    assert event["metrics"]["original_uplink_bytes"] is None
    assert event["metrics"]["transmitted_uplink_bytes"] is None
    assert event["metrics"]["compression_ratio"] is None
    assert event["metrics"]["reduction_percent"] is None
    assert event["metrics"]["overall_sparsity_percent"] is None
    assert event["metrics"]["aggregate_error"] is None
    assert event["configuration"]["dp_enabled"] is False
    assert event["configuration"]["masking_enabled"] is False
    assert event["configuration"]["epsilon"] is None


def test_jsonl_append_multiple_rounds_and_separate_experiments(tmp_path):
    events_a = tmp_path / "exp_a" / "telemetry" / "events.jsonl"
    events_b = tmp_path / "exp_b" / "telemetry" / "events.jsonl"

    for r in (1, 2):
        ev = build_round_event(
            run_id="exp_a",
            round_num=r,
            total_rounds=2,
            clients_expected=2,
            clients_completed=2,
            clients_failed=0,
            training_loss=1.0 / r,
        )
        write_jsonl_event(events_a, ev)

    ev_b = build_round_event(
        run_id="exp_b",
        round_num=1,
        total_rounds=1,
        clients_expected=3,
        clients_completed=3,
        clients_failed=0,
    )
    write_jsonl_event(events_b, ev_b)

    parsed_a = read_jsonl_events(events_a)
    parsed_b = read_jsonl_events(events_b)
    assert len(parsed_a) == 2
    assert [e["round"] for e in parsed_a] == [1, 2]
    assert len(parsed_b) == 1
    assert parsed_b[0]["run_id"] == "exp_b"


def test_failed_round_recording(tmp_path):
    events_path = tmp_path / "events.jsonl"
    recorder = RoundTelemetryRecorder(
        events_path,
        run_id="fail_test",
        total_rounds=2,
        clients_expected=2,
        model="TinyTextModel",
    )
    recorder.start_round(1)
    recorder.record_fit_aborted(
        server_round=1,
        clients_completed=0,
        clients_failed=2,
        trainable_parameters=153,
        error_message="All updates contained NaN.",
    )
    events = read_jsonl_events(events_path)
    assert len(events) == 1
    assert events[0]["event_type"] == "round_failed"
    assert events[0]["status"] == "failed"
    assert events[0]["metrics"]["aggregate_error"] == "All updates contained NaN."


def test_compression_ratio_only_when_valid_measurements_exist():
    ratio, reduction = compute_compression_metrics(1000, 250)
    assert ratio == 4.0
    assert reduction == 75.0

    assert compute_compression_metrics(None, 250) == (None, None)
    assert compute_compression_metrics(1000, None) == (None, None)
    assert compute_compression_metrics(0, 250) == (None, None)
    assert compute_compression_metrics(1000, 0) == (None, None)


def test_no_fabricated_communication_metrics_in_recorder(tmp_path):
    events_path = tmp_path / "events.jsonl"
    recorder = RoundTelemetryRecorder(
        events_path,
        run_id="no_comm_metrics",
        total_rounds=1,
        clients_expected=2,
    )
    recorder.record_fit_success(
        server_round=1,
        clients_completed=2,
        clients_failed=0,
        trainable_parameters=153,
        valid_fit_metrics=[(2, {"loss": 0.8}), (4, {"loss": 0.5})],
    )
    recorder.record_evaluate_result(
        server_round=1,
        validation_loss=0.6,
        eval_metrics=[],
    )
    events = read_jsonl_events(events_path)
    assert len(events) == 1
    m = events[0]["metrics"]
    assert m["training_loss"] == pytest.approx(0.6)
    assert m["validation_loss"] == pytest.approx(0.6)
    assert m["original_uplink_bytes"] is None
    assert m["transmitted_uplink_bytes"] is None
    assert m["compression_ratio"] is None
    assert m["reduction_percent"] is None


def test_invalid_event_and_sensitive_fields_rejected():
    bad_event = build_round_event(
        run_id="r1",
        round_num=1,
        total_rounds=1,
        clients_expected=2,
        clients_completed=2,
        clients_failed=0,
    )
    bad_event["schema_version"] = "0.9"
    with pytest.raises(ValueError, match="schema_version"):
        validate_event(bad_event)

    bad_event["schema_version"] = "1.0"
    bad_event["raw_prompts"] = ["secret prompt"]
    with pytest.raises(ValueError, match="Forbidden"):
        validate_event(bad_event)


def test_no_raw_data_in_serialized_telemetry(tmp_path):
    events_path = tmp_path / "events.jsonl"
    ev = build_round_event(
        run_id="privacy_check",
        round_num=1,
        total_rounds=1,
        clients_expected=2,
        clients_completed=2,
        clients_failed=0,
        training_loss=0.42,
    )
    write_jsonl_event(events_path, ev)
    text = events_path.read_text(encoding="utf-8")
    for forbidden in ("raw_prompts", "raw_responses", "privacy_mask", "raw_delta"):
        assert forbidden not in text


def test_write_run_summary(tmp_path):
    summary_path = tmp_path / "summary.json"
    ev = build_round_event(
        run_id="sum_test",
        round_num=1,
        total_rounds=1,
        clients_expected=2,
        clients_completed=2,
        clients_failed=0,
        training_loss=0.5,
    )
    write_run_summary(
        summary_path,
        run_id="sum_test",
        status="completed",
        total_rounds=1,
        clients_expected=2,
        events=[ev],
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["run_id"] == "sum_test"
    assert summary["status"] == "completed"
    assert summary["completed_rounds"] == 1
    assert summary["failed_rounds"] == 0
    assert summary["events_recorded"] == 1


def test_runner_creates_telemetry_dir_and_records_failed_run(tmp_path):
    cfg = ExperimentConfig(
        num_clients=2,
        num_rounds=1,
        seed=42,
        client_dataset_sizes=(2, 4),
        experiment_id="runner_fail_tel",
        output_dir=tmp_path,
    )

    def failing_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="crashed\n")

    result = run_experiment(cfg, project_root=tmp_path, runner_fn=failing_run)
    assert result.success is False
    assert result.events_path is not None and result.events_path.is_file()
    assert result.summary_path is not None and result.summary_path.is_file()

    events = read_jsonl_events(result.events_path)
    assert len(events) == 1
    assert events[0]["event_type"] == "run_failed"
    assert events[0]["status"] == "failed"

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["status"] == "failed"
    assert summary["failed_rounds"] == 1
    assert events[0]["data_source"] == "synthetic"
    assert events[0]["execution_mode"] == "in_process_simulation"


def test_data_source_and_execution_mode_contract(tmp_path):
    assert resolve_data_source("synthetic") == "synthetic"
    assert resolve_data_source("recorded") == "recorded"
    assert DEFAULT_EXECUTION_MODE == "in_process_simulation"

    events_path = tmp_path / "events.jsonl"
    recorder = RoundTelemetryRecorder(
        events_path,
        run_id="contract_check",
        total_rounds=1,
        clients_expected=2,
        data_source=resolve_data_source("synthetic"),
    )
    recorder.record_fit_success(
        server_round=1,
        clients_completed=2,
        clients_failed=0,
        trainable_parameters=153,
        valid_fit_metrics=[(2, {"loss": 1.0})],
    )
    recorder.record_evaluate_result(
        server_round=1,
        validation_loss=1.1,
        eval_metrics=[],
    )
    events = read_jsonl_events(events_path)
    assert len(events) == 1
    assert events[0]["data_source"] == "synthetic"
    assert events[0]["execution_mode"] == "in_process_simulation"
