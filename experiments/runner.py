"""Reusable Flower experiment runner."""

import os
from pathlib import Path
import subprocess
import sys
from typing import Callable, Dict, List, Mapping, Optional, Union

from experiments.config import ExperimentConfig, ExperimentResult
from experiments.telemetry import (
    DEFAULT_EXECUTION_MODE,
    build_round_event,
    read_jsonl_events,
    resolve_data_source,
    write_jsonl_event,
    write_run_summary,
)

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_flwr_executable() -> str:
    """Resolve the flwr CLI executable, preferring the active Python environment."""
    candidate = Path(sys.executable).with_name("flwr")
    if candidate.is_file():
        return str(candidate)
    return "flwr"


def build_subprocess_env(
    base_env: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Build subprocess environment ensuring loopback bypasses any HTTP proxy."""
    env = dict(os.environ if base_env is None else base_env)
    for key in ("NO_PROXY", "no_proxy"):
        existing = [item.strip() for item in env.get(key, "").split(",") if item.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in existing:
                existing.append(host)
        env[key] = ",".join(existing)
    return env


def build_flower_command(
    config: ExperimentConfig,
    project_root: Union[str, Path] = DEFAULT_PROJECT_ROOT,
    flwr_executable: Optional[str] = None,
    telemetry_dir: Optional[Union[str, Path]] = None,
) -> List[str]:
    """Construct the modern `flwr run` CLI command for an experiment configuration."""
    flwr_bin = flwr_executable or resolve_flwr_executable()
    run_cfg = config.to_run_config(telemetry_dir=telemetry_dir)
    run_cfg_str = " ".join(
        f'{key}="{value}"' if isinstance(value, str) else f"{key}={value}"
        for key, value in run_cfg.items()
    )
    return [
        flwr_bin,
        "run",
        str(Path(project_root)),
        "--stream",
        f"--federation-config=num-supernodes={config.num_clients}",
        f"--run-config={run_cfg_str}",
    ]


def prepare_experiment_dir(output_dir: Union[str, Path], experiment_id: str) -> Path:
    """Create a unique experiment output directory without overwriting existing runs."""
    exp_dir = Path(output_dir) / experiment_id
    if exp_dir.exists():
        raise FileExistsError(
            f"Experiment output directory already exists: {exp_dir}. "
            "Choose a new experiment_id to avoid overwriting previous results."
        )
    exp_dir.mkdir(parents=True, exist_ok=False)
    return exp_dir


def run_experiment(
    config: ExperimentConfig,
    project_root: Optional[Union[str, Path]] = None,
    runner_fn: Optional[Callable[..., subprocess.CompletedProcess]] = None,
    flwr_executable: Optional[str] = None,
) -> ExperimentResult:
    """Validate config, prepare output artifacts, and execute the Flower experiment."""
    if not isinstance(config, ExperimentConfig):
        raise TypeError(f"Expected ExperimentConfig, got {type(config).__name__}.")

    root = Path(project_root) if project_root is not None else DEFAULT_PROJECT_ROOT
    exp_dir = prepare_experiment_dir(config.output_dir, config.experiment_id)

    resolved_config_path = exp_dir / "resolved_config.toml"
    resolved_config_path.write_text(config.to_toml(), encoding="utf-8")

    telemetry_dir = exp_dir / "telemetry"
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    events_path = telemetry_dir / "events.jsonl"
    summary_path = telemetry_dir / "summary.json"

    command = build_flower_command(
        config=config,
        project_root=root,
        flwr_executable=flwr_executable,
        telemetry_dir=telemetry_dir,
    )
    env = build_subprocess_env()
    exec_fn = runner_fn or subprocess.run

    try:
        completed = exec_fn(
            command,
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
        returncode = int(completed.returncode)
    except OSError as exc:
        stdout = ""
        stderr = str(exc)
        returncode = 1

    log_path = exp_dir / "flower_run.log"
    log_sections = [
        f"COMMAND: {' '.join(command)}",
        f"RETURNCODE: {returncode}",
        "--- STDOUT ---",
        stdout.rstrip(),
        "--- STDERR ---",
        stderr.rstrip(),
    ]
    log_path.write_text("\n".join(log_sections) + "\n", encoding="utf-8")

    success = returncode == 0
    error_message = None if success else f"Flower run failed with exit code {returncode}."

    events = read_jsonl_events(events_path)
    if not success and not any(e.get("status") == "failed" for e in events):
        failure_event = build_round_event(
            run_id=config.experiment_id,
            round_num=len(events),
            total_rounds=config.num_rounds,
            clients_expected=config.num_clients,
            clients_completed=0,
            clients_failed=config.num_clients,
            status="failed",
            event_type="run_failed",
            data_source=resolve_data_source(config.mode),
            model="TinyTextModel" if config.mode == "synthetic" else None,
            training_method="synthetic_sgd" if config.mode == "synthetic" else None,
            execution_mode=DEFAULT_EXECUTION_MODE,
            aggregate_error=error_message,
        )
        write_jsonl_event(events_path, failure_event)
        events = read_jsonl_events(events_path)

    write_run_summary(
        summary_path,
        run_id=config.experiment_id,
        status="completed" if success else "failed",
        total_rounds=config.num_rounds,
        clients_expected=config.num_clients,
        events=events,
        error_message=error_message,
    )

    return ExperimentResult(
        experiment_id=config.experiment_id,
        output_dir=exp_dir,
        resolved_config_path=resolved_config_path,
        log_path=log_path,
        command=command,
        returncode=returncode,
        success=success,
        stdout=stdout,
        stderr=stderr,
        error_message=error_message,
        events_path=events_path,
        summary_path=summary_path,
    )
