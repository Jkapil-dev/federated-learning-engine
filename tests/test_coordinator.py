import numpy as np
from flwr.common import FitRes, Parameters, Status, Code, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.client_proxy import ClientProxy
from server.strategy import FederatedCoordinator

class MockClientProxy(ClientProxy):
    def __init__(self, cid: str):
        super().__init__(cid)
    def get_properties(self, ins, timeout, group_id):
        pass
    def get_parameters(self, ins, timeout, group_id):
        pass
    def fit(self, ins, timeout, group_id):
        pass
    def evaluate(self, ins, timeout, group_id):
        pass
    def reconnect(self, ins, timeout, group_id):
        pass

def test_federated_coordinator_aggregation():
    # Initial parameters: a 2x2 matrix of zeros
    initial_params = [np.zeros((2, 2))]
    
    # Create the coordinator
    coordinator = FederatedCoordinator(initial_parameters=initial_params)
    
    # Client 1 returns a delta of ones, trained on 10 examples
    delta_1 = [np.ones((2, 2))]
    fit_res_1 = FitRes(
        status=Status(code=Code.OK, message=""),
        parameters=ndarrays_to_parameters(delta_1),
        num_examples=10,
        metrics={},
    )
    
    # Client 2 returns a delta of twos, trained on 30 examples
    delta_2 = [np.full((2, 2), 2.0)]
    fit_res_2 = FitRes(
        status=Status(code=Code.OK, message=""),
        parameters=ndarrays_to_parameters(delta_2),
        num_examples=30,
        metrics={},
    )
    
    results = [
        (MockClientProxy("client_1"), fit_res_1),
        (MockClientProxy("client_2"), fit_res_2),
    ]
    
    # Aggregate
    parameters_aggregated, metrics_aggregated = coordinator.aggregate_fit(
        server_round=1,
        results=results,
        failures=[]
    )
    
    # Expected weighted delta calculation:
    # total examples = 10 + 30 = 40
    # weight 1 = 10/40 = 0.25
    # weight 2 = 30/40 = 0.75
    # expected_delta = 0.25 * 1.0 + 0.75 * 2.0 = 0.25 + 1.5 = 1.75
    # global_parameters = 0.0 + 1.75 = 1.75
    
    aggregated_ndarrays = parameters_to_ndarrays(parameters_aggregated)
    expected_result = np.full((2, 2), 1.75)
    
    assert len(aggregated_ndarrays) == 1
    assert np.allclose(aggregated_ndarrays[0], expected_result), f"Expected {expected_result}, got {aggregated_ndarrays[0]}"
    
    # Also verify the internal state of the coordinator was updated
    assert np.allclose(coordinator.global_parameters[0], expected_result)
    
def test_coordinator_no_results():
    initial_params = [np.zeros((2, 2))]
    coordinator = FederatedCoordinator(initial_parameters=initial_params)
    
    parameters_aggregated, metrics_aggregated = coordinator.aggregate_fit(
        server_round=1,
        results=[],
        failures=[]
    )
    
    assert parameters_aggregated is None
    assert metrics_aggregated == {}
if __name__ == "__main__":
    test_federated_coordinator_aggregation()
    test_coordinator_no_results()
    print("All tests passed!")
