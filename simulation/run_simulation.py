# LEGACY: This file uses the deprecated fl.simulation.start_simulation()
# Please use the modern `flwr run` CLI from the project root instead.
# This file is kept only as a legacy development artifact.

import flwr as fl
import numpy as np
from flwr.app import Context
from server.strategy import create_strategy
from model.simple_model import initial_parameters

from client.federated_client import FederatedClient
from client.trainer import TinyTextTrainer

print("STARTING SIMULATION")

def print_predictions(parameters, label):
    import torch
    from model.simple_model import TinyTextModel, WORD_TO_IDX, IDX_TO_WORD
    model = TinyTextModel()
    if parameters:
        params_dict = zip(model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        model.load_state_dict(state_dict, strict=True)
    
    model.eval()
    print("\n" + "="*60)
    print(f"GLOBAL MODEL {label}")
    print("="*60)
    with torch.no_grad():
        for inp in ["hello", "bye", "good", "see"]:
            x = torch.tensor([WORD_TO_IDX[inp]], dtype=torch.long)
            out = model(x)
            pred = IDX_TO_WORD[out.argmax(dim=-1).item()]
            print(f"Input: {inp:10} | Prediction: {pred}")
    print("="*60 + "\n")

def client_fn(context: Context):
    print(f"CREATING CLIENT {context.node_id}")
    if int(context.node_id) % 2 == 0:
        dataset = [("hello", "hi"), ("good", "morning")]
    else:
        dataset = [("bye", "goodbye"), ("see", "you")]
    
    trainer = TinyTextTrainer(dataset=dataset)
    return FederatedClient(trainer=trainer).to_client()

strategy = create_strategy(initial_parameters())
print_predictions(initial_parameters(), "BEFORE TRAINING")

fl.simulation.start_simulation(
    client_fn=client_fn,
    num_clients=2,
    config=fl.server.ServerConfig(num_rounds=3),
    strategy=strategy,
)

print_predictions(strategy.global_parameters, "AFTER ROUND 3")

print("SIMULATION FINISHED")