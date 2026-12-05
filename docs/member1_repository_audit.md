# Member 1: Repository Audit and Stabilization Report

**Repository:** `https://github.com/Jkapil-dev/federated-learning-engine.git`  
**Branch:** `member1/orchestration-reliability`  
**Audit Date:** December 6, 2026  

---

## 1. Repository Structure

The repository root (`federated-learning-engine`, checked out locally at `federated-rlhf/`) contains:

```text
federated-learning-engine/
├── client/
│   ├── client_app.py          # Flower ClientApp entry point
│   ├── federated_client.py    # NumPyClient wrapper computing parameter deltas
│   ├── llm_trainer.py         # Hugging Face / PEFT LoRA trainer (train/eval stubs)
│   └── trainer.py             # ClientTrainer ABC and TinyTextTrainer
├── server/
│   ├── server_app.py          # Flower ServerApp entry point
│   └── strategy.py            # FederatedCoordinator (extends FedAvg)
├── model/
│   └── simple_model.py        # TinyTextModel and vocabulary definitions
├── simulation/
│   └── run_simulation.py      # Legacy simulation script (deprecated start_simulation API)
├── tests/
│   ├── test_client.py         # Unit tests for FederatedClient delta & eval delegation
│   ├── test_coordinator.py    # Unit tests for FederatedCoordinator aggregation
│   └── test_llm_trainer.py    # Unit tests for LLMTrainer LoRA parameter roundtrip
├── config/                    # Empty placeholder directory
├── data/                      # Empty placeholder directory
├── utils/                     # Empty placeholder directory
├── docs/
│   └── member1_repository_audit.md
├── pyproject.toml             # Hatchling build config, dependencies, and Flower app manifest
├── requirements.txt           # Pinned environment freeze
├── README.md                  # Project documentation
├── LICENSE
└── .gitignore
```

---

## 2. Current Component Responsibilities

- **`server/server_app.py`**: Defines `server_fn(context: Context)` and `app = ServerApp(server_fn=server_fn)`. Reads `num-server-rounds` from `context.run_config` (default `3`), initializes `FederatedCoordinator` via `create_strategy(initial_parameters())`, and returns `ServerAppComponents`.
- **`server/strategy.py`**: Defines `FederatedCoordinator(fl.server.strategy.FedAvg)`. Stores `self.global_parameters` and `self.initial_parameters`. Overrides `aggregate_fit` to treat incoming client parameters as deltas, perform sample-weighted averaging via `flwr.server.strategy.aggregate.aggregate`, and update `self.global_parameters = global_param + delta_param`.
- **`client/client_app.py`**: Defines `client_fn(context: Context)` and `app = ClientApp(client_fn=client_fn)`. Partitions a toy dataset by `context.node_id % 2`, instantiates `TinyTextTrainer`, and returns `FederatedClient(trainer=trainer).to_client()`.
- **`client/federated_client.py`**: Defines `FederatedClient(fl.client.NumPyClient)`. Delegates `fit` and `evaluate` to an injected `ClientTrainer`. In `fit`, computes `delta = [u - p for u, p in zip(updated_parameters, parameters)]` and returns `(delta, num_examples, metrics)`.
- **`client/trainer.py`**: Defines `ClientTrainer` abstract base class (`train`, `evaluate`) and `TinyTextTrainer` (10-epoch SGD training with `CrossEntropyLoss` on `TinyTextModel`).
- **`client/llm_trainer.py`**: Defines `LLMTrainer(ClientTrainer)` with `AutoTokenizer`, `AutoModelForCausalLM`, and `peft.get_peft_model(..., LoraConfig(task_type=TaskType.CAUSAL_LM, ...))`. Implements `get_lora_parameters()` and `set_lora_parameters()`. `train()` and `evaluate()` are currently stubs returning `0` examples and unchanged parameters.
- **`model/simple_model.py`**: Defines `TinyTextModel` (embedding + linear layer over a 9-token vocabulary) and `initial_parameters()`.
- **`simulation/run_simulation.py`**: Legacy standalone script using `fl.simulation.start_simulation()`.

---

## 3. Current Architecture and Execution Flow

1. `flwr run . --stream` starts a local SuperLink and spawns 2 simulated SuperNodes (Flower 1.32+ default).
2. `ServerApp` (`server.server_app:app`) initializes `FederatedCoordinator` with `initial_parameters()` from `TinyTextModel` and `ServerConfig(num_rounds=3)`.
3. For each round (`1..3`):
   - `configure_fit` samples all 2 clients and dispatches global parameters.
   - `ClientApp` (`client.client_app:app`) instantiates `FederatedClient` with `TinyTextTrainer` and a node-specific 2-pair dataset.
   - `FederatedClient.fit` delegates to `TinyTextTrainer.train`, computes `delta = updated_parameters - parameters`, and returns `(delta, num_examples, metrics)`.
   - `FederatedCoordinator.aggregate_fit` converts deltas to ndarrays, computes sample-weighted average delta via `aggregate(weights_results)`, adds the aggregated delta to `self.global_parameters`, and returns the updated global parameters.
   - `configure_evaluate` samples both clients; `FederatedClient.evaluate` delegates to `TinyTextTrainer.evaluate` and returns `(loss, num_examples, metrics)`.

---

## 4. Python and Flower Versions Verified

Executed in the project virtual environment (`.venv`):

- **Python:** `Python 3.11.15` (`.venv/bin/python --version`)
- **Flower:** `flwr 1.33.0` (`.venv/bin/python -m pip show flwr`)
- **Dependency consistency:** `.venv/bin/python -m pip check` -> `No broken requirements found.`

---

## 5. Existing Test Results

Command executed:
```bash
.venv/bin/python -m pytest tests/ -v
```

Result: **7 passed, 3 warnings in 7.61s** (all tests passed without modification):
- `tests/test_client.py::test_federated_client_delta_computation` — PASSED
- `tests/test_client.py::test_federated_client_evaluate_delegation` — PASSED
- `tests/test_coordinator.py::test_federated_coordinator_aggregation` — PASSED
- `tests/test_coordinator.py::test_coordinator_no_results` — PASSED
- `tests/test_llm_trainer.py::test_llm_trainer_can_be_configured_without_downloading_model` — PASSED
- `tests/test_llm_trainer.py::test_llm_trainer_identifies_lora_parameters` — PASSED
- `tests/test_llm_trainer.py::test_lora_parameter_conversion_roundtrip_as_numpy_arrays` — PASSED

*(The 3 warnings are `peft` `UserWarning`s regarding `fan_in_fan_out` for `Conv1D` in `GPT2LMHeadModel`.)*

---

## 6. Exact Working Launch Commands

### Canonical Launch (Verified Working)
```bash
.venv/bin/flwr run . --stream
```
*(In environments where `HTTP_PROXY`/`HTTPS_PROXY` is set without loopback bypass, run with `NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost .venv/bin/flwr run . --stream`.)*

Observed execution results from `flwr run . --stream`:
- Local SuperLink started on `127.0.0.1:39093`; Flower Simulation ran with 2 simulated SuperNodes.
- `ServerApp` initialized with `num_rounds=3` and initial global parameter norm `8.333206`.
- All 3 rounds completed with 2/2 client participation, 0 failures, `TinyTextTrainer` execution, client delta computation, weighted federated delta aggregation (`Total examples: 4`), and global parameter updates:
  - Round 1: global norm `8.333206 -> 8.643279`, distributed eval loss `0.7562362253665924`
  - Round 2: global norm `8.643279 -> 9.031636`, distributed eval loss `0.29377828538417816`
  - Round 3: global norm `9.031636 -> 9.326019`, distributed eval loss `0.13878074288368225`
- Run finished 3 rounds in `26.23s` (exit code `0`).

### Legacy Simulation Script (Not Recommended)
`python simulation/run_simulation.py` prints a `DEPRECATED FEATURE: flwr.simulation.start_simulation() is deprecated` warning and was blocked in the sandboxed environment on Ray GCS port binding (`127.0.0.1:60910`). It was not run outside the sandbox because `flwr run . --stream` is the canonical, supported launch path.

---

## 7. Deprecated API Findings

- **`simulation/run_simulation.py`**: Calls `fl.simulation.start_simulation()`, which Flower 1.33.0 explicitly marks as deprecated (`DEPRECATED FEATURE: flwr.simulation.start_simulation() is deprecated. Instead, use the flwr run CLI command...`).
- **`server/strategy.py` & `client/federated_client.py`**: Use `flwr.server.strategy.FedAvg` + `flwr.client.NumPyClient` via `ServerAppComponents` and `.to_client()`. These execute cleanly without deprecation warnings on `flwr 1.33.0`.

---

## 8. Dependency Findings

- `pyproject.toml` declares `flwr[simulation]>=1.33.0`, `numpy`, `peft`, `torch`, and `transformers`. During `flwr run . --stream`, `uv sync` resolved and installed all required runtime dependencies (including `ray` and `accelerate`) into Flower's isolated runtime environment without conflict.
- `requirements.txt` contained a pinned remote Git editable reference (`-e git+https://github.com/Jkapil-dev/federated-learning-engine.git@7a9e0eb550dbb08d450b9e8970d82d9003332d65#egg=federated_rlhf`), which would check out an old commit over the network instead of installing the local working tree.
- `pyproject.toml` contains a duplicated `# CONFIGURATION MIGRATION NOTICE` comment block (lines 35–48 and 51–64); left intact as non-functional comments.

---

## 9. Problems Discovered and Corrections Made

1. **`README.md` incorrect clone path**: Changed `cd federated-learning-engine/federated-rlhf` to `cd federated-learning-engine` and updated the architecture tree root label to match the repository layout.
2. **`README.md` deprecated quick-start**: Promoted `flwr run . --stream` to the canonical launch method, documented the `NO_PROXY=127.0.0.1,localhost` note for proxied environments, and moved `simulation/run_simulation.py` to a clearly marked Legacy/Deprecated section.
3. **`README.md` component status**: Added explicit documentation distinguishing verified working components from placeholders/stubs.
4. **`requirements.txt` remote editable pin**: Replaced the pinned Git commit editable URL with `-e .` so `pip install -r requirements.txt` installs the local repository.

---

## 10. Verification Status Summary

### Verified Working Functionality
- `ServerApp` and `ClientApp` initialization and wiring via `pyproject.toml` (`server.server_app:app`, `client.client_app:app`).
- `FederatedCoordinator` sample-weighted delta aggregation and global parameter updates across 3 rounds.
- `FederatedClient` delegation to `TinyTextTrainer` and exact delta calculation (`local - global`).
- `TinyTextTrainer` local training and evaluation (distributed loss decreased from `0.756` to `0.139` across 3 rounds).
- `LLMTrainer` initialization with `transformers` + `peft` LoRA adapters and NumPy parameter roundtrip (verified via unit tests with synthetic `GPT2Config` model).
- All 7 unit tests in `tests/`.

### Identified but Unimplemented Functionality (Assigned to Tasks 2–5)
- `LLMTrainer.train()` and `LLMTrainer.evaluate()` are stubs returning `0` examples and unchanged parameters.
- `FederatedCoordinator` does not validate `num_examples > 0` before calling `aggregate()` (if all clients return `0` examples, e.g., from the `LLMTrainer` stub, `aggregate()` will raise `ZeroDivisionError`), nor does it validate NaN/Inf, tensor shapes, or missing/empty results beyond `if not results`.
- No `fit_metrics_aggregation_fn` or `evaluate_metrics_aggregation_fn` is configured (Flower logs warnings on round 1).
- No structured experiment runner, configuration loader, or JSON/JSONL telemetry logging exists (`config/`, `data/`, `utils/` are empty).

### Issues That Could Not Be Verified
- Real Hugging Face model download and LLM fine-tuning (out of scope for Task 1; skipped per instructions).
- Multi-node distributed deployment (`flower-superlink` + `flower-supernode` across separate processes/machines).
- Full completion of legacy `simulation/run_simulation.py` (Ray GCS port binding blocked in sandbox; deprecated in favor of `flwr run`).

---

## 11. Known Limitations and Environment Requirements

- **Python:** 3.11.15 verified (`.venv`).
- **Flower:** `flwr[simulation]>=1.33.0` required; `1.33.0` verified.
- **Local SuperLink & Simulation:** Requires loopback port binding (`127.0.0.1`) and Ray actor spawning. In environments with `HTTP_PROXY`/`HTTPS_PROXY` set, `NO_PROXY=127.0.0.1,localhost` must be set so gRPC does not route loopback traffic through the HTTP proxy.
