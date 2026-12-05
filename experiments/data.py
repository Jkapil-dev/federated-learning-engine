"""Deterministic seeding and synthetic client dataset generation."""

import random
from typing import Any, List, Mapping, Optional, Tuple

import numpy as np
import torch

from model.simple_model import VOCAB


def set_global_seed(seed: int) -> None:
    """Seed Python random, NumPy, and PyTorch CPU RNGs."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def derive_client_seed(base_seed: int, partition_id: int) -> int:
    """Derive a deterministic non-negative seed for a client partition."""
    if isinstance(base_seed, bool) or not isinstance(base_seed, int) or base_seed < 0:
        raise ValueError(f"base_seed must be a non-negative integer, got {base_seed!r}.")
    if isinstance(partition_id, bool) or not isinstance(partition_id, int) or partition_id < 0:
        raise ValueError(f"partition_id must be a non-negative integer, got {partition_id!r}.")
    return (base_seed * 1000003 + partition_id + 1) % (2**31 - 1)


def parse_partition_id(
    node_config: Optional[Mapping[str, Any]],
    node_id: Optional[int] = None,
) -> int:
    """Extract and validate a client's stable partition ID from Flower node_config."""
    raw_partition = None
    if node_config is not None and "partition-id" in node_config:
        raw_partition = node_config["partition-id"]
    elif node_id is not None:
        raw_partition = node_id

    if raw_partition is None or isinstance(raw_partition, bool):
        raise ValueError(f"Missing or invalid partition-id: {raw_partition!r}.")

    try:
        partition_id = int(raw_partition)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid partition-id: {raw_partition!r}.") from exc

    if partition_id < 0:
        raise ValueError(f"partition-id must be non-negative, got {partition_id}.")
    return partition_id


def generate_synthetic_client_dataset(
    partition_id: int,
    num_examples: int,
    seed: int,
) -> List[Tuple[str, str]]:
    """Generate deterministic synthetic (input, target) pairs from TinyTextModel's vocabulary."""
    if isinstance(num_examples, bool) or not isinstance(num_examples, int) or num_examples <= 0:
        raise ValueError(f"num_examples must be a positive integer, got {num_examples!r}.")

    client_seed = derive_client_seed(seed, partition_id)
    rng = random.Random(client_seed)
    tokens = [word for word in VOCAB if word != "<pad>"]

    dataset: List[Tuple[str, str]] = []
    for _ in range(num_examples):
        inp = rng.choice(tokens)
        tgt = rng.choice(tokens)
        dataset.append((inp, tgt))
    return dataset
