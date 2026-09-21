# LEGACY: This file uses the deprecated fl.simulation.start_simulation()
# Please use the modern `flwr run` CLI from the project root instead.
# This file is kept only as a legacy development artifact.

import flwr as fl
import numpy as np
from flwr.app import Context
from server.strategy import create_strategy
from model.simple_model import initial_parameters

print("STARTING SIMULATION")

class Client(fl.client.NumPyClient):
    def get_parameters(self, config):
        return initial_parameters()

    def fit(self, parameters, config):
        print("CLIENT TRAINING")
        updated = [p + np.random.rand(*p.shape) for p in parameters]
        delta = [u - p for u, p in zip(updated, parameters)]
        return delta, 1, {}

    def evaluate(self, parameters, config):
        return 0.0, 1, {}

def client_fn(context: Context):
    print(f"CREATING CLIENT {context.node_id}")
    return Client().to_client()

strategy = create_strategy(initial_parameters())

fl.simulation.start_simulation(
    client_fn=client_fn,
    num_clients=2,
    config=fl.server.ServerConfig(num_rounds=3),
    strategy=strategy,
)

print("SIMULATION FINISHED")