# Member 1: Configurable Federated Experiment Runner

**Branch:** `member1/orchestration-reliability`  
**Scope:** Task 2 — Experiment Configuration, Synthetic Data Generation, Seed Management, and Flower CLI Runner  

---

## 1. Public Configuration Structure

Defined in [`experiments/config.py`](../experiments/config.py):

- **`ExperimentConfig`** (frozen dataclass with `__post_init__` validation):
  - `num_clients: int = 2` — integer in `[2, 5]`.
  - `num_rounds: int = 3` — positive integer (`>= 1`).
  - `seed: int = 42` — non-negative integer (`>= 0`).
  - `client_dataset_sizes: Tuple[int, ...] = (2, 4)` — accepts a comma-separated string or integer sequence; length must equal `num_clients`, all values `>= 1`.
  - `local_epochs: int = 10` — positive integer (`>= 1`).
  - `learning_rate: float = 0.5` — positive finite float (`> 0`).
  - `experiment_id: str = "exp_001"` — 1–64 chars matching `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`.
  - `output_dir: Path = Path("outputs")` — base directory for experiment artifacts.
  - `mode: str = "synthetic"` — execution mode (currently `"synthetic"`).
- **`ExperimentResult`** (frozen dataclass):
  - `experiment_id`, `output_dir`, `resolved_config_path`, `log_path`, `command`, `returncode`, `success`, `stdout`, `stderr`, `error_message`.

---

## 2. Public Runner Interface

Defined in [`experiments/runner.py`](../experiments/runner.py) and [`experiments/run_experiment.py`](../experiments/run_experiment.py):

```python
from experiments.config import ExperimentConfig
from experiments.runner import run_experiment

config = ExperimentConfig(
    num_clients=3,
    num_rounds=2,
    seed=42,
    client_dataset_sizes=(2, 4, 8),
    local_epochs=3,
    learning_rate=0.1,
    experiment_id="synthetic_demo_001",
    output_dir="outputs",
    mode="synthetic",
)
result = run_experiment(config)
```

CLI entrypoint:

```bash
python -m experiments.run_experiment \
    --clients 3 \
    --rounds 2 \
    --seed 42 \
    --client-dataset-sizes 2,4,8 \
    --local-epochs 3 \
    --learning-rate 0.1 \
    --experiment-id synthetic_demo_001 \
    --output-dir outputs \
    --mode synthetic
```

`run_experiment`:
1. Validates `ExperimentConfig`.
2. Creates `<output_dir>/<experiment_id>/` (raising `FileExistsError` if it already exists).
3. Writes `resolved_config.toml`.
4. Builds `flwr run . --stream --federation-config=num-supernodes=<N> --run-config=...`.
5. Ensures `127.0.0.1` and `localhost` are included in `NO_PROXY` / `no_proxy` for the subprocess.
6. Executes `flwr run`, writes `flower_run.log`, and returns `ExperimentResult` (reporting `success=False` and `returncode != 0` on failure).

---

## 3. Trainer Injection Interface (Member 2 Integration)

Defined in [`client/trainer.py`](../client/trainer.py) and [`client/client_app.py`](../client/client_app.py):

- `ClientTrainer` remains the abstract base class (`train(parameters, config)` and `evaluate(parameters, config)`).
- `TinyTextTrainer.train(parameters, config)` reads `local_epochs` and `learning_rate` from `config` (falling back to `10` and `0.5`).
- `TrainerFactory = Callable[[str, Any, Mapping[str, Any]], ClientTrainer]` and `build_client_fn(trainer_factory=...)` allow Member 2 to inject a custom trainer (such as a TinyLlama trainer) without modifying `ExperimentConfig`, `run_experiment`, `FederatedCoordinator`, or `ServerApp`.

---

## 4. Client Data Generation & Reproducibility

Defined in [`experiments/data.py`](../experiments/data.py):

- `set_global_seed(seed)` seeds Python `random`, `numpy.random`, and `torch.manual_seed` before `initial_parameters()` in `server/server_app.py` and before client dataset generation in `client/client_app.py`.
- `parse_partition_id(node_config, node_id)` reads `context.node_config["partition-id"]` (falling back to `node_id` if absent).
- `derive_client_seed(base_seed, partition_id)` deterministically computes a per-client seed.
- `generate_synthetic_client_dataset(partition_id, num_examples, seed)` generates `num_examples` deterministic `(input_word, target_word)` pairs from `TinyTextModel`'s vocabulary (`VOCAB`, excluding `<pad>`). These synthetic examples are strictly for testing federated orchestration and unequal sample weighting—not real human preference data.

**Reproducibility boundary:** Same seed and configuration produce identical initial model parameters and synthetic client datasets on the same CPU/software stack; bitwise determinism across different hardware or nondeterministic GPU kernels is not guaranteed.

---

## 5. Flower Runtime Configuration

`pyproject.toml` defines the `[tool.flwr.app.config]` keys required by `flwr run --run-config`:

- `num-server-rounds`
- `seed`
- `client-dataset-sizes`
- `local-epochs`
- `learning-rate`
- `mode`
- `experiment-id`

`server/server_app.py` propagates `local_epochs` and `learning_rate` to clients via `on_fit_config_fn` in `FederatedCoordinator` (`server/strategy.py`).

---

## 6. Output Directory Structure

```text
outputs/
└── <experiment_id>/
    ├── resolved_config.toml
    └── flower_run.log
```

Existing experiment directories are never silently overwritten.
