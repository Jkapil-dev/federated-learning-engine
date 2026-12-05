from typing import Dict, List, Optional, Tuple, Union

import flwr as fl
import numpy as np
from flwr.common import (
    FitRes,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy.aggregate import aggregate

from server.aggregation_validation import (
    validate_round_results,
    validate_tensor_list,
)


def _calculate_norm(parameters: List[np.ndarray]) -> float:
    if not parameters:
        return 0.0
    return float(np.sqrt(sum(np.sum(p**2) for p in parameters)))


class FederatedCoordinator(fl.server.strategy.FedAvg):
    def __init__(self, initial_parameters: List[np.ndarray], *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.global_parameters = [np.array(p, copy=True) for p in initial_parameters]
        self.initial_parameters = ndarrays_to_parameters(self.global_parameters)

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Validate client updates and transactionally aggregate weighted deltas."""
        validation = validate_round_results(
            results=results,
            failures=failures,
            global_parameters=self.global_parameters,
            accept_failures=self.accept_failures,
        )

        for rejected in validation.rejected_updates:
            print(f"[VALIDATION] Rejected {rejected.client_id}: {rejected.reason}")

        if validation.should_abort:
            print(
                f"[VALIDATION] Aborting round {server_round}: "
                f"{validation.abort_reason}"
            )
            return None, {}

        print("\n" + "=" * 60)
        print(f"FEDERATED ROUND {server_round}")
        print("=" * 60)

        print("\n[SERVER]")
        print(f"Received {len(validation.valid_updates)} valid client update(s)")

        weights_results = []
        for i, update in enumerate(validation.valid_updates):
            delta_norm = _calculate_norm(update.delta)
            print(f"Client {i+1} ({update.client_id}) delta norm: {delta_norm:.6f}")
            weights_results.append((update.delta, update.num_examples))

        print("\n[SERVER]")
        print("Aggregating client updates")
        print("Aggregation method: Weighted Federated Delta Aggregation")
        print(f"Total examples: {validation.total_examples}")

        try:
            weighted_delta = aggregate(weights_results)
            agg_delta_norm = _calculate_norm(weighted_delta)
            print(f"Aggregated delta norm: {agg_delta_norm:.6f}")

            prev_global_norm = _calculate_norm(self.global_parameters)
            candidate_parameters = [
                np.asarray(global_param + delta_param, dtype=global_param.dtype)
                for global_param, delta_param in zip(
                    self.global_parameters, weighted_delta
                )
            ]
            validate_tensor_list(
                candidate_parameters,
                self.global_parameters,
                label="candidate global parameters",
            )
        except Exception as exc:
            print(
                f"[VALIDATION] Aborting round {server_round} before commit: {exc}"
            )
            return None, {}

        # Commit only after weighted aggregation and candidate validation succeed.
        self.global_parameters = [
            np.array(param, copy=True) for param in candidate_parameters
        ]
        new_global_norm = _calculate_norm(self.global_parameters)

        print("\n[SERVER]")
        print("Updating global parameters")
        print(f"Previous global parameter norm: {prev_global_norm:.6f}")
        print(f"New global parameter norm: {new_global_norm:.6f}")
        print("\n" + "-" * 60)
        print(f"ROUND {server_round} AGGREGATION COMPLETE")
        print("-" * 60 + "\n")

        parameters_aggregated = ndarrays_to_parameters(self.global_parameters)

        metrics_aggregated: Dict[str, Scalar] = {}
        if self.fit_metrics_aggregation_fn:
            valid_cids = {update.client_id for update in validation.valid_updates}
            fit_metrics = [
                (res.num_examples, res.metrics)
                for idx, (proxy, res) in enumerate(results)
                if (getattr(proxy, "cid", None) or f"client_{idx + 1}") in valid_cids
            ]
            metrics_aggregated = self.fit_metrics_aggregation_fn(fit_metrics)
        elif server_round == 1:
            print("WARNING : No fit_metrics_aggregation_fn provided")

        return parameters_aggregated, metrics_aggregated


def create_strategy(initial_parameters, **kwargs):
    return FederatedCoordinator(initial_parameters=initial_parameters, **kwargs)
