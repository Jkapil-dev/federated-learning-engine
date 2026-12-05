from pathlib import Path
from typing import Dict

from flwr.common import Context, Scalar
from flwr.server import ServerApp, ServerAppComponents, ServerConfig

from experiments.data import set_global_seed
from experiments.telemetry import RoundTelemetryRecorder, resolve_data_source
from model.simple_model import initial_parameters
from server.strategy import create_strategy


def server_fn(context: Context):
    seed = int(context.run_config.get("seed", 42))
    set_global_seed(seed)

    num_rounds = int(context.run_config.get("num-server-rounds", 3))
    num_clients = int(context.run_config.get("num-clients", 2))
    local_epochs = int(context.run_config.get("local-epochs", 10))
    learning_rate = float(context.run_config.get("learning-rate", 0.5))
    mode = str(context.run_config.get("mode", "synthetic"))
    experiment_id = str(context.run_config.get("experiment-id", "default"))
    telemetry_dir = str(context.run_config.get("telemetry-dir", ""))

    telemetry_recorder = None
    if telemetry_dir:
        telemetry_recorder = RoundTelemetryRecorder(
            events_path=Path(telemetry_dir) / "events.jsonl",
            run_id=experiment_id,
            total_rounds=num_rounds,
            clients_expected=num_clients,
            data_source=resolve_data_source(mode),
            model="TinyTextModel" if mode == "synthetic" else None,
            training_method="synthetic_sgd" if mode == "synthetic" else None,
            execution_mode="in_process_simulation",
        )

    def on_fit_config(server_round: int) -> Dict[str, Scalar]:
        return {
            "server_round": server_round,
            "local_epochs": local_epochs,
            "learning_rate": learning_rate,
        }

    strategy = create_strategy(
        initial_parameters(),
        on_fit_config_fn=on_fit_config,
        telemetry_recorder=telemetry_recorder,
    )
    config = ServerConfig(num_rounds=num_rounds)

    return ServerAppComponents(strategy=strategy, config=config)


app = ServerApp(server_fn=server_fn)
