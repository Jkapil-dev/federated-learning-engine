import flwr as fl
from flwr.common import (
    Parameters,
    FitRes,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.strategy.aggregate import aggregate
from flwr.server.client_proxy import ClientProxy
from typing import List, Tuple, Optional, Union, Dict
import numpy as np

def _calculate_norm(parameters):
    if not parameters:
        return 0.0
    return float(np.sqrt(sum(np.sum(p**2) for p in parameters)))

class FederatedCoordinator(fl.server.strategy.FedAvg):
    def __init__(self, initial_parameters: List[np.ndarray], *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.global_parameters = initial_parameters
        # We need to tell the server what the initial parameters are
        self.initial_parameters = ndarrays_to_parameters(initial_parameters)

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Aggregate fit results using weighted average of deltas."""
        if not results:
            return None, {}
        
        # Do not aggregate if there are failures and failures are not accepted
        if not self.accept_failures and failures:
            return None, {}

        print("\n" + "="*60)
        print(f"FEDERATED ROUND {server_round}")
        print("="*60)
        
        print("\n[SERVER]")
        print(f"Received updates from {len(results)} clients")

        # Convert results to ndarrays (these are deltas) and weights
        weights_results = []
        for i, (client_proxy, fit_res) in enumerate(results):
            delta_ndarrays = parameters_to_ndarrays(fit_res.parameters)
            delta_norm = _calculate_norm(delta_ndarrays)
            print(f"Client {i+1} delta norm: {delta_norm:.6f}")
            weights_results.append((delta_ndarrays, fit_res.num_examples))

        total_examples = sum(num for _, num in weights_results)
        print(f"\n[SERVER]")
        print("Aggregating client updates")
        print("Aggregation method: Weighted Federated Delta Aggregation")
        print(f"Total examples: {total_examples}")

        # Calculate weighted delta: Σ (num_examples_i / total_examples) * delta_i
        weighted_delta = aggregate(weights_results)
        agg_delta_norm = _calculate_norm(weighted_delta)
        print(f"Aggregated delta norm: {agg_delta_norm:.6f}")

        prev_global_norm = _calculate_norm(self.global_parameters)

        # Update global parameters: global_parameters = global_parameters + weighted_delta
        self.global_parameters = [
            global_param + delta_param 
            for global_param, delta_param in zip(self.global_parameters, weighted_delta)
        ]

        new_global_norm = _calculate_norm(self.global_parameters)

        print("\n[SERVER]")
        print("Updating global parameters")
        print(f"Previous global parameter norm: {prev_global_norm:.6f}")
        print(f"New global parameter norm: {new_global_norm:.6f}")
        print("\n" + "-"*60)
        print(f"ROUND {server_round} AGGREGATION COMPLETE")
        print("-"*60 + "\n")

        # Convert back to Parameters
        parameters_aggregated = ndarrays_to_parameters(self.global_parameters)

        # Aggregate custom metrics if aggregation fn was provided
        metrics_aggregated = {}
        if self.fit_metrics_aggregation_fn:
            fit_metrics = [(res.num_examples, res.metrics) for _, res in results]
            metrics_aggregated = self.fit_metrics_aggregation_fn(fit_metrics)
        elif server_round == 1:  # Only log this warning once
            print("WARNING : No fit_metrics_aggregation_fn provided")

        return parameters_aggregated, metrics_aggregated

def create_strategy(initial_parameters, **kwargs):
    return FederatedCoordinator(initial_parameters=initial_parameters, **kwargs)