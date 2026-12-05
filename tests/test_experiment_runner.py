import subprocess
from pathlib import Path

import pytest

from experiments.config import ExperimentConfig
from experiments.runner import build_flower_command, build_subprocess_env, run_experiment


def test_build_flower_command_includes_federation_and_run_config(tmp_path):
    cfg = ExperimentConfig(
        num_clients=3,
        num_rounds=2,
        seed=42,
        client_dataset_sizes=(2, 4, 8),
        local_epochs=3,
        learning_rate=0.1,
        experiment_id="cmd_test",
        output_dir=tmp_path,
    )
    cmd = build_flower_command(cfg, project_root=tmp_path, flwr_executable="/venv/bin/flwr")
    assert cmd[0] == "/venv/bin/flwr"
    assert cmd[1] == "run"
    assert "--stream" in cmd
    assert "--federation-config=num-supernodes=3" in cmd
    run_cfg_args = [arg for arg in cmd if arg.startswith("--run-config=")]
    assert len(run_cfg_args) == 1
    run_cfg = run_cfg_args[0]
    assert "num-server-rounds=2" in run_cfg
    assert "seed=42" in run_cfg
    assert 'client-dataset-sizes="2,4,8"' in run_cfg
    assert "local-epochs=3" in run_cfg
    assert "learning-rate=0.1" in run_cfg


def test_build_subprocess_env_sets_loopback_no_proxy():
    env = build_subprocess_env({"HTTP_PROXY": "http://127.0.0.1:60672", "NO_PROXY": "10.0.0.1"})
    assert "127.0.0.1" in env["NO_PROXY"]
    assert "localhost" in env["NO_PROXY"]
    assert "10.0.0.1" in env["NO_PROXY"]


def test_run_experiment_creates_outputs_and_prevents_overwrite(tmp_path):
    cfg = ExperimentConfig(
        num_clients=2,
        num_rounds=1,
        seed=42,
        client_dataset_sizes=(2, 4),
        experiment_id="exp_001",
        output_dir=tmp_path,
    )

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="ok output\n", stderr="")

    result = run_experiment(cfg, project_root=tmp_path, runner_fn=fake_run)
    assert result.success is True
    assert result.returncode == 0
    assert result.resolved_config_path.is_file()
    assert result.log_path.is_file()
    assert "experiment_id = \"exp_001\"" in result.resolved_config_path.read_text(encoding="utf-8")
    assert "ok output" in result.log_path.read_text(encoding="utf-8")

    with pytest.raises(FileExistsError, match="already exists"):
        run_experiment(cfg, project_root=tmp_path, runner_fn=fake_run)


def test_run_experiment_reports_execution_failure(tmp_path):
    cfg = ExperimentConfig(
        num_clients=2,
        num_rounds=1,
        seed=42,
        client_dataset_sizes=(2, 4),
        experiment_id="exp_fail",
        output_dir=tmp_path,
    )

    def failing_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom\n")

    result = run_experiment(cfg, project_root=tmp_path, runner_fn=failing_run)
    assert result.success is False
    assert result.returncode == 1
    assert "exit code 1" in (result.error_message or "")
    assert "boom" in result.log_path.read_text(encoding="utf-8")
