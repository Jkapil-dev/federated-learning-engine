# Federated RLHF using Flower

A federated learning framework built on [Flower (flwr)](https://flower.ai/) designed for distributed Reinforcement Learning from Human Feedback (RLHF) and fine-tuning with parameter-efficient techniques (LoRA / PEFT).

---

## Architecture Overview

```
federated-learning-engine/
├── client/                     # Federated client implementation & training
│   ├── client_app.py           # Flower ClientApp definition
│   ├── federated_client.py     # Parameter delta computation & fit/evaluate hooks
│   ├── trainer.py              # Base ClientTrainer and TinyTextTrainer
│   └── llm_trainer.py          # PEFT/LoRA Causal LM trainer (train/evaluate are stubs)
├── server/                     # Federated server implementation & strategy
│   ├── server_app.py           # Flower ServerApp definition
│   └── strategy.py             # Custom FederatedCoordinator strategy
├── model/                      # Model definitions & weight initialization
│   └── simple_model.py
├── simulation/                 # Legacy simulation runner (deprecated API)
│   └── run_simulation.py
├── tests/                      # Unit & integration test suite
│   ├── test_client.py
│   ├── test_coordinator.py
│   └── test_llm_trainer.py
├── config/                     # Placeholder for experiment configurations
├── data/                       # Placeholder for datasets
├── utils/                      # Placeholder for shared utilities
├── pyproject.toml              # Flower app config & package specs
└── requirements.txt            # Frozen environment dependencies
```

---

## Prerequisites

- **Python**: Version `3.10` or `3.11` (recommended)
- **OS**: macOS, Linux, or Windows (WSL recommended for Windows users)
- **Virtual Environment tool**: `venv`, `conda`, or `uv`

---

## Getting Started (How to Run on Any System)

### Step 1: Clone the Repository
```bash
git clone https://github.com/Jkapil-dev/federated-learning-engine.git
cd federated-learning-engine
```

### Step 2: Create and Activate a Virtual Environment

**On Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**On Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**On Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

Install the project along with its dependencies:

```bash
# Upgrade pip
python -m pip install --upgrade pip

# Install project and required dependencies
pip install -e .

# Or install from requirements.txt:
pip install -r requirements.txt
```

---

## Running the Project

### Canonical Launch: Flower CLI (`flwr run`)

Run the Flower application in local simulation mode (verified with `flwr 1.33.0`):

```bash
flwr run . --stream
```

To override the number of federated rounds on the fly:
```bash
flwr run . --run-config num-server-rounds=5 --stream
```

> **Note:** On environments with an HTTP proxy configured (`HTTP_PROXY`/`HTTPS_PROXY`), ensure loopback addresses bypass the proxy so local gRPC connections to SuperLink succeed:
> ```bash
> NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost flwr run . --stream
> ```

---

### Distributed Deployment (SuperLink + SuperNodes)

For a multi-machine or multi-process setup across different nodes:

1. **Start the SuperLink (Federation Coordinator):**
   ```bash
   flower-superlink --insecure
   ```

2. **Start Client SuperNodes on each machine / terminal:**
   ```bash
   flower-supernode --insecure --superlink 127.0.0.1:9092
   ```

3. **Submit the App to the SuperLink:**
   ```bash
   flwr run .
   ```

---

### Legacy Simulation Script (Deprecated)

`simulation/run_simulation.py` uses `flwr.simulation.start_simulation()`, which is deprecated in modern Flower (`flwr >= 1.13`). It is preserved only as a historical development artifact; use `flwr run . --stream` for all new runs.

---

## Running Tests

To run the full test suite (verified passing with `pytest`):

```bash
python -m pytest tests/ -v
```

Or run individual test modules directly:
```bash
python -m pytest tests/test_client.py -v
python -m pytest tests/test_coordinator.py -v
python -m pytest tests/test_llm_trainer.py -v
```

---

## Component Status

### Implemented & Verified
- **ServerApp & Strategy** ([`server/server_app.py`](server/server_app.py), [`server/strategy.py`](server/strategy.py)): `FederatedCoordinator` extends `FedAvg` with weighted federated delta aggregation and global parameter updates.
- **ClientApp & Client** ([`client/client_app.py`](client/client_app.py), [`client/federated_client.py`](client/federated_client.py)): `FederatedClient` delegates local training via `ClientTrainer` and returns parameter deltas (`local - global`).
- **Demonstration Model & Trainer** ([`model/simple_model.py`](model/simple_model.py), [`client/trainer.py`](client/trainer.py)): `TinyTextModel` and `TinyTextTrainer` execute end-to-end training and evaluation across federated rounds.
- **LoRA Parameter Management** ([`client/llm_trainer.py`](client/llm_trainer.py)): `LLMTrainer` initializes Hugging Face `transformers` + `peft` LoRA adapters and converts LoRA parameters to/from NumPy arrays.

### Placeholders & Upcoming Work
- **LLM Training / Evaluation**: `LLMTrainer.train()` and `LLMTrainer.evaluate()` in [`client/llm_trainer.py`](client/llm_trainer.py) are currently stubs returning zero examples and unchanged parameters.
- **Placeholder Directories**: `config/`, `data/`, and `utils/` are currently empty.
- **Remaining Member 1 Modules**: Experiment runner, aggregation validation, structured JSON/JSONL telemetry, and reliability hardening are planned for Tasks 2–5.
