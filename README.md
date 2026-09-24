# Federated RLHF using Flower

A federated learning framework built on [Flower (flwr)](https://flower.ai/) designed for distributed Reinforcement Learning from Human Feedback (RLHF) and fine-tuning with parameter-efficient techniques (LoRA / PEFT).

---

## Architecture Overview

```
federated-rlhf/
├── client/                     # Federated client implementation & training
│   ├── client_app.py           # Flower ClientApp definition
│   ├── federated_client.py     # Parameter delta computation & fit/evaluate hooks
│   ├── trainer.py              # Base ClientTrainer and ToyTrainer
│   └── llm_trainer.py          # PEFT/LoRA Causal LM trainer (Transformers)
├── server/                     # Federated server implementation & strategy
│   ├── server_app.py           # Flower ServerApp definition
│   └── strategy.py             # Custom FederatedCoordinator strategy
├── model/                      # Model definitions & weight initialization
│   └── simple_model.py
├── simulation/                 # Local simulation runner
│   └── run_simulation.py
├── tests/                      # Unit & integration test suite
│   ├── test_client.py
│   ├── test_coordinator.py
│   └── test_llm_trainer.py
└── pyproject.toml              # Flower app config & package specs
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
cd federated-learning-engine/federated-rlhf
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

You can run the project in multiple ways depending on your use case:

### Option A: Local Simulation (Quickest & Recommended)

Run the multi-client federated training simulation using Flower VCE (Virtual Client Engine):

```bash
python simulation/run_simulation.py
```

This will:
1. Spin up a local Ray actor pool.
2. Initialize global model parameters.
3. Coordinate multiple virtual clients over specified federated rounds.
4. Compute parameter updates, aggregate them via the custom `FederatedCoordinator` strategy, and print the evaluation loss history.

---

### Option B: Using Flower CLI (`flwr run`)

To run as a native Flower App (Flower 1.13+ / 1.33+):

```bash
# Run local app in simulation mode or against a local SuperLink
flwr run . --stream
```

To adjust the number of training rounds or configurations on the fly:
```bash
flwr run . --run-config num-server-rounds=5 --stream
```

---

### Option C: Distributed Deployment (SuperLink + SuperNodes)

For a real multi-machine or multi-process setup across different nodes:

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

## Running Tests

To verify that the client trainer, coordinator aggregation logic, and LoRA integration are working correctly:

```bash
pytest tests/ -v
```

Or run individual test modules directly:
```bash
python -m pytest tests/test_client.py -v
python -m pytest tests/test_coordinator.py -v
python -m pytest tests/test_llm_trainer.py -v
```

---

## Customizing Trainers & Models

- **Toy Trainer**: Found in [`client/trainer.py`](client/trainer.py), useful for lightweight debugging without requiring a GPU.
- **LLM / LoRA Trainer**: Found in [`client/llm_trainer.py`](client/llm_trainer.py), leverages HuggingFace `transformers` and `peft` to fine-tune causal language models using LoRA adapters.
- **Aggregation Strategy**: Found in [`server/strategy.py`](server/strategy.py), implements weighted federated delta aggregation.
