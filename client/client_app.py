from typing import Optional

from flwr.client import ClientApp
from flwr.common import Context

from client.federated_client import FederatedClient
from client.trainer import TrainerFactory, default_trainer_factory
from experiments.config import parse_client_dataset_sizes
from experiments.data import (
    derive_client_seed,
    generate_synthetic_client_dataset,
    parse_partition_id,
    set_global_seed,
)


def build_client_fn(trainer_factory: Optional[TrainerFactory] = None):
    """Build a Flower client_fn with configurable data generation and trainer injection."""
    factory = trainer_factory or default_trainer_factory

    def client_fn(context: Context):
        partition_id = parse_partition_id(context.node_config, node_id=context.node_id)
        seed = int(context.run_config.get("seed", 42))
        mode = str(context.run_config.get("mode", "synthetic"))
        dataset_sizes = parse_client_dataset_sizes(
            str(context.run_config.get("client-dataset-sizes", "2,4"))
        )

        if partition_id >= len(dataset_sizes):
            raise ValueError(
                f"partition_id {partition_id} out of range for "
                f"client-dataset-sizes={dataset_sizes}."
            )

        client_seed = derive_client_seed(seed, partition_id)
        set_global_seed(client_seed)
        dataset = generate_synthetic_client_dataset(
            partition_id=partition_id,
            num_examples=dataset_sizes[partition_id],
            seed=seed,
        )
        print(
            f"[CLIENT partition={partition_id}] "
            f"dataset_size={len(dataset)} client_seed={client_seed}"
        )

        trainer = factory(mode, dataset, context.run_config)
        return FederatedClient(trainer=trainer).to_client()

    return client_fn


client_fn = build_client_fn()
app = ClientApp(client_fn=client_fn)
