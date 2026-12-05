import numpy as np
import flwr as fl
from model.simple_model import initial_parameters
from client.trainer import ClientTrainer

def _calculate_norm(parameters):
    if not parameters:
        return 0.0
    return float(np.sqrt(sum(np.sum(p**2) for p in parameters)))

class FederatedClient(fl.client.NumPyClient):
    def __init__(self, trainer: ClientTrainer):
        self.trainer = trainer

    def get_parameters(self, config):
        return initial_parameters()

    def fit(self, parameters, config):
        print(f"\n[CLIENT]")
        print("Receiving global parameters")
        before_norm = _calculate_norm(parameters)
        print(f"Global parameter norm: {before_norm:.6f}")
        
        trainer_name = self.trainer.__class__.__name__
        print(f"\n[CLIENT]")
        print(f"Starting local training using {trainer_name}")

        # 1. Delegate local training to the trainer interface
        updated_parameters, num_examples, metrics = self.trainer.train(parameters, config)

        print("Local training completed")
        after_norm = _calculate_norm(updated_parameters)

        # 2. Compute the exact delta (local - global)
        delta = [u - p for u, p in zip(updated_parameters, parameters)]
        delta_norm = _calculate_norm(delta)

        print(f"\n[CLIENT]")
        print(f"Local parameter norm: {after_norm:.6f}")
        print(f"Delta norm: {delta_norm:.6f}")
        print(f"Number of examples: {num_examples}")
        print(f"Fit metrics: {metrics}")

        # 3. Future Member 3 privacy processing on delta can happen here
        
        return delta, num_examples, metrics

    def evaluate(self, parameters, config):
        print("\n[CLIENT]")
        print("Evaluating global parameters")
        loss, num_examples, metrics = self.trainer.evaluate(parameters, config)
        print(f"Evaluation: Loss: {loss:.6f}")
        return loss, num_examples, metrics