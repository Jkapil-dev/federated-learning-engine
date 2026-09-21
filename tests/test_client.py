import numpy as np
from client.federated_client import FederatedClient
from client.trainer import ClientTrainer
from typing import List, Tuple, Dict, Any

class MockTrainer(ClientTrainer):
    def __init__(self, expected_returned_parameters: List[np.ndarray]):
        self.expected_returned_parameters = expected_returned_parameters
        self.train_called = False
        self.evaluate_called = False

    def train(self, parameters: List[np.ndarray], config: Dict[str, Any]) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        self.train_called = True
        return self.expected_returned_parameters, 10, {"loss": 0.5}

    def evaluate(self, parameters: List[np.ndarray], config: Dict[str, Any]) -> Tuple[float, int, Dict[str, Any]]:
        self.evaluate_called = True
        return 0.5, 10, {}

def test_federated_client_delta_computation():
    # Global parameters: a 2x2 matrix of zeros
    global_params = [np.zeros((2, 2))]
    
    # Mock trainer returns a 2x2 matrix of ones as local parameters
    local_params = [np.ones((2, 2))]
    trainer = MockTrainer(expected_returned_parameters=local_params)
    
    client = FederatedClient(trainer=trainer)
    
    # Run fit
    delta, num_examples, metrics = client.fit(parameters=global_params, config={})
    
    # Delta should be local - global = ones - zeros = ones
    assert trainer.train_called
    assert len(delta) == 1
    assert np.allclose(delta[0], np.ones((2, 2)))
    assert num_examples == 10
    assert metrics == {"loss": 0.5}

def test_federated_client_evaluate_delegation():
    global_params = [np.zeros((2, 2))]
    trainer = MockTrainer(expected_returned_parameters=[])
    client = FederatedClient(trainer=trainer)
    
    loss, num_examples, metrics = client.evaluate(parameters=global_params, config={})
    
    assert trainer.evaluate_called
    assert loss == 0.5
    assert num_examples == 10

if __name__ == "__main__":
    test_federated_client_delta_computation()
    test_federated_client_evaluate_delegation()
    print("All client tests passed!")
