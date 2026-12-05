from typing import Dict

from flwr.common import Context, Scalar
from flwr.server import ServerApp, ServerAppComponents, ServerConfig

from experiments.data import set_global_seed
from model.simple_model import initial_parameters
from server.strategy import create_strategy


def server_fn(context: Context):
    seed = int(context.run_config.get("seed", 42))
    set_global_seed(seed)

    num_rounds = int(context.run_config.get("num-server-rounds", 3))
    local_epochs = int(context.run_config.get("local-epochs", 10))
    learning_rate = float(context.run_config.get("learning-rate", 0.5))

    def on_fit_config(server_round: int) -> Dict[str, Scalar]:
        return {
            "server_round": server_round,
            "local_epochs": local_epochs,
            "learning_rate": learning_rate,
        }

    strategy = create_strategy(
        initial_parameters(),
        on_fit_config_fn=on_fit_config,
    )
    config = ServerConfig(num_rounds=num_rounds)

    return ServerAppComponents(strategy=strategy, config=config)


app = ServerApp(server_fn=server_fn)
