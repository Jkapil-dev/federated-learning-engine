from typing import Any, Dict, List, Tuple

import numpy as np
from flwr.common import Context

from client.client_app import build_client_fn
from client.federated_client import FederatedClient
from client.trainer import ClientTrainer, TinyTextTrainer
from experiments.data import (
    generate_synthetic_client_dataset,
    parse_partition_id,
    set_global_seed,
)
from model.simple_model import initial_parameters


def test_synthetic_dataset_exact_cardinality():
    sizes = [2, 5, 1, 7, 3]
    for partition_id, expected_size in enumerate(sizes):
        ds = generate_synthetic_client_dataset(
            partition_id=partition_id,
            num_examples=expected_size,
            seed=42,
        )
        assert len(ds) == expected_size


def test_synthetic_dataset_deterministic_for_same_seed():
    ds_a = generate_synthetic_client_dataset(partition_id=1, num_examples=6, seed=123)
    ds_b = generate_synthetic_client_dataset(partition_id=1, num_examples=6, seed=123)
    assert ds_a == ds_b


def test_synthetic_dataset_varies_with_seed_and_partition():
    ds_seed_1 = generate_synthetic_client_dataset(partition_id=0, num_examples=8, seed=1)
    ds_seed_2 = generate_synthetic_client_dataset(partition_id=0, num_examples=8, seed=2)
    ds_part_1 = generate_synthetic_client_dataset(partition_id=1, num_examples=8, seed=1)
    assert ds_seed_1 != ds_seed_2
    assert ds_seed_1 != ds_part_1


def test_initial_parameters_reproducible_with_seed():
    set_global_seed(99)
    params_a = initial_parameters()
    set_global_seed(99)
    params_b = initial_parameters()
    for a, b in zip(params_a, params_b):
        assert np.allclose(a, b)


def test_tiny_text_trainer_configurable_epochs_and_lr():
    dataset = [("hello", "hi"), ("good", "morning")]
    set_global_seed(42)
    base_params = initial_parameters()

    trainer_1 = TinyTextTrainer(dataset=dataset)
    updated_1, n1, metrics_1 = trainer_1.train(
        base_params, {"local_epochs": 1, "learning_rate": 0.05}
    )

    trainer_2 = TinyTextTrainer(dataset=dataset)
    updated_2, n2, metrics_2 = trainer_2.train(
        base_params, {"local_epochs": 5, "learning_rate": 0.5}
    )

    assert n1 == 2 and n2 == 2
    assert metrics_1["local_epochs"] == 1
    assert metrics_1["learning_rate"] == 0.05
    assert metrics_2["local_epochs"] == 5
    assert metrics_2["learning_rate"] == 0.5
    assert not np.allclose(updated_1[0], updated_2[0])


def test_trainer_injection_and_interface_compatibility():
    class CustomMember2Trainer(ClientTrainer):
        def __init__(self, dataset):
            self.dataset = dataset

        def train(
            self, parameters: List[np.ndarray], config: Dict[str, Any]
        ) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
            return [p + 1.0 for p in parameters], len(self.dataset), {"custom": True}

        def evaluate(
            self, parameters: List[np.ndarray], config: Dict[str, Any]
        ) -> Tuple[float, int, Dict[str, Any]]:
            return 0.25, len(self.dataset), {"custom": True}

    client_fn = build_client_fn(
        trainer_factory=lambda mode, dataset, run_cfg: CustomMember2Trainer(dataset)
    )
    context = Context(
        run_id=1,
        node_id=100,
        node_config={"partition-id": 1},
        state=None,
        run_config={"seed": 42, "client-dataset-sizes": "2,5", "mode": "synthetic"},
    )
    flwr_client = client_fn(context)
    numpy_client = flwr_client.numpy_client
    assert isinstance(numpy_client, FederatedClient)
    assert isinstance(numpy_client.trainer, CustomMember2Trainer)
    assert len(numpy_client.trainer.dataset) == 5


def test_parse_partition_id_prefers_node_config():
    assert parse_partition_id({"partition-id": 3}, node_id=999) == 3
    assert parse_partition_id({}, node_id=2) == 2
