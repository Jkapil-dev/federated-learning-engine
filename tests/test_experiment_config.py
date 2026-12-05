import pytest

from experiments.config import ExperimentConfig, parse_client_dataset_sizes


def test_valid_config_two_clients():
    cfg = ExperimentConfig(
        num_clients=2,
        num_rounds=2,
        seed=42,
        client_dataset_sizes=(2, 6),
        local_epochs=3,
        learning_rate=0.1,
        experiment_id="exp_two",
        output_dir="outputs",
        mode="synthetic",
    )
    assert cfg.num_clients == 2
    assert cfg.client_dataset_sizes == (2, 6)
    assert cfg.client_dataset_sizes_str == "2,6"


def test_valid_config_five_clients():
    cfg = ExperimentConfig(
        num_clients=5,
        num_rounds=1,
        seed=7,
        client_dataset_sizes="1,2,4,6,8",
        local_epochs=2,
        learning_rate=0.05,
        experiment_id="exp_five",
    )
    assert cfg.num_clients == 5
    assert cfg.client_dataset_sizes == (1, 2, 4, 6, 8)


@pytest.mark.parametrize("bad_clients", [0, 1, 6, -2, True])
def test_rejects_invalid_client_counts(bad_clients):
    with pytest.raises(ValueError, match="num_clients"):
        ExperimentConfig(
            num_clients=bad_clients,
            client_dataset_sizes="2,4",
        )


@pytest.mark.parametrize("bad_rounds", [0, -1, -5, True])
def test_rejects_invalid_round_counts(bad_rounds):
    with pytest.raises(ValueError, match="num_rounds"):
        ExperimentConfig(num_rounds=bad_rounds)


def test_parses_unequal_dataset_sizes():
    assert parse_client_dataset_sizes("2, 4, 8") == (2, 4, 8)
    assert parse_client_dataset_sizes([3, 1, 5]) == (3, 1, 5)


def test_rejects_mismatched_dataset_size_count():
    with pytest.raises(ValueError, match="must match num_clients"):
        ExperimentConfig(
            num_clients=3,
            client_dataset_sizes="2,4",
        )


@pytest.mark.parametrize("bad_sizes", ["0,4", "2,-3", "2,abc", ""])
def test_rejects_invalid_dataset_sizes(bad_sizes):
    with pytest.raises(ValueError):
        ExperimentConfig(num_clients=2, client_dataset_sizes=bad_sizes)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": -1},
        {"local_epochs": 0},
        {"learning_rate": 0.0},
        {"learning_rate": -0.1},
        {"learning_rate": float("nan")},
        {"experiment_id": "../escape"},
        {"experiment_id": "bad id"},
        {"mode": "unsupported"},
    ],
)
def test_rejects_other_invalid_fields(kwargs):
    with pytest.raises(ValueError):
        ExperimentConfig(**kwargs)
