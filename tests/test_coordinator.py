import numpy as np
import pytest
from flwr.common import (
    Code,
    FitRes,
    Status,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy

import server.strategy as strategy_module
from server.aggregation_validation import validate_client_update, validate_round_results, validate_tensor_list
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


def _make_fit_res(arrays, num_examples, metrics=None):
    return FitRes(
        status=Status(code=Code.OK, message=""),
        parameters=ndarrays_to_parameters(arrays),
        num_examples=num_examples,
        metrics=metrics or {},
    )


def _snapshot_params(coordinator: FederatedCoordinator):
    return [np.array(p, copy=True) for p in coordinator.global_parameters]


def _assert_params_unchanged(coordinator: FederatedCoordinator, snapshot):
    assert len(coordinator.global_parameters) == len(snapshot)
    for actual, expected in zip(coordinator.global_parameters, snapshot):
        np.testing.assert_array_equal(actual, expected)


def test_federated_coordinator_aggregation():
    initial_params = [np.zeros((2, 2))]
    coordinator = FederatedCoordinator(initial_parameters=initial_params)

    fit_res_1 = _make_fit_res([np.ones((2, 2))], 10)
    fit_res_2 = _make_fit_res([np.full((2, 2), 2.0)], 30)

    results = [
        (MockClientProxy("client_1"), fit_res_1),
        (MockClientProxy("client_2"), fit_res_2),
    ]
    parameters_aggregated, metrics_aggregated = coordinator.aggregate_fit(
        server_round=1, results=results, failures=[]
    )

    aggregated_ndarrays = parameters_to_ndarrays(parameters_aggregated)
    expected_result = np.full((2, 2), 1.75)

    assert len(aggregated_ndarrays) == 1
    assert np.allclose(aggregated_ndarrays[0], expected_result)
    assert np.allclose(coordinator.global_parameters[0], expected_result)
    assert metrics_aggregated == {}


def test_three_client_weighted_aggregation():
    initial_params = [np.full((2, 2), 1.0, dtype=np.float32)]
    coordinator = FederatedCoordinator(initial_parameters=initial_params)

    results = [
        (MockClientProxy("c1"), _make_fit_res([np.full((2, 2), 1.0, dtype=np.float32)], 1)),
        (MockClientProxy("c2"), _make_fit_res([np.full((2, 2), 2.0, dtype=np.float32)], 2)),
        (MockClientProxy("c3"), _make_fit_res([np.full((2, 2), 3.0, dtype=np.float32)], 3)),
    ]
    params_agg, _ = coordinator.aggregate_fit(server_round=1, results=results, failures=[])
    assert params_agg is not None
    # weighted delta = (1*1 + 2*2 + 3*3) / 6 = 14/6 = 7/3; global = 1 + 7/3 = 10/3
    expected = np.full((2, 2), 1.0 + 14.0 / 6.0, dtype=np.float32)
    np.testing.assert_allclose(parameters_to_ndarrays(params_agg)[0], expected, rtol=1e-6)
    np.testing.assert_allclose(coordinator.global_parameters[0], expected, rtol=1e-6)


def test_multiple_consecutive_rounds():
    initial_params = [np.zeros((2, 2), dtype=np.float32)]
    coordinator = FederatedCoordinator(initial_parameters=initial_params)

    r1_results = [
        (MockClientProxy("c1"), _make_fit_res([np.full((2, 2), 2.0, dtype=np.float32)], 2)),
        (MockClientProxy("c2"), _make_fit_res([np.full((2, 2), 4.0, dtype=np.float32)], 2)),
    ]
    coordinator.aggregate_fit(server_round=1, results=r1_results, failures=[])
    np.testing.assert_allclose(coordinator.global_parameters[0], np.full((2, 2), 3.0, dtype=np.float32))

    r2_results = [
        (MockClientProxy("c1"), _make_fit_res([np.full((2, 2), -1.0, dtype=np.float32)], 1)),
        (MockClientProxy("c2"), _make_fit_res([np.full((2, 2), 3.0, dtype=np.float32)], 3)),
    ]
    coordinator.aggregate_fit(server_round=2, results=r2_results, failures=[])
    # round 2 delta = (-1 + 9)/4 = 2.0 -> global = 3.0 + 2.0 = 5.0
    np.testing.assert_allclose(coordinator.global_parameters[0], np.full((2, 2), 5.0, dtype=np.float32))


def test_coordinator_no_results():
    initial_params = [np.zeros((2, 2))]
    coordinator = FederatedCoordinator(initial_parameters=initial_params)
    before = _snapshot_params(coordinator)

    parameters_aggregated, metrics_aggregated = coordinator.aggregate_fit(
        server_round=1, results=[], failures=[]
    )

    assert parameters_aggregated is None
    assert metrics_aggregated == {}
    _assert_params_unchanged(coordinator, before)


def test_rejects_incorrect_tensor_count():
    coordinator = FederatedCoordinator(
        initial_parameters=[np.zeros((2, 2)), np.zeros((3,))],
        accept_failures=False,
    )
    before = _snapshot_params(coordinator)
    results = [(MockClientProxy("c1"), _make_fit_res([np.ones((2, 2))], 5))]

    params_agg, _ = coordinator.aggregate_fit(server_round=1, results=results, failures=[])
    assert params_agg is None
    _assert_params_unchanged(coordinator, before)


def test_rejects_incorrect_tensor_shape():
    coordinator = FederatedCoordinator(
        initial_parameters=[np.zeros((2, 2))],
        accept_failures=False,
    )
    before = _snapshot_params(coordinator)
    results = [(MockClientProxy("c1"), _make_fit_res([np.ones((2, 3))], 5))]

    params_agg, _ = coordinator.aggregate_fit(server_round=1, results=results, failures=[])
    assert params_agg is None
    _assert_params_unchanged(coordinator, before)


@pytest.mark.parametrize(
    "bad_array",
    [
        np.ones((2, 2), dtype=np.int64),
        np.ones((2, 2), dtype=np.complex64),
        np.ones((2, 2), dtype=np.float64),  # unsafe precision loss for float32 global
    ],
)
def test_rejects_incompatible_numeric_dtype(bad_array):
    coordinator = FederatedCoordinator(
        initial_parameters=[np.zeros((2, 2), dtype=np.float32)],
        accept_failures=False,
    )
    before = _snapshot_params(coordinator)
    results = [(MockClientProxy("c1"), _make_fit_res([bad_array], 5))]

    params_agg, _ = coordinator.aggregate_fit(server_round=1, results=results, failures=[])
    assert params_agg is None
    _assert_params_unchanged(coordinator, before)


@pytest.mark.parametrize(
    "unsupported_array",
    [
        np.ones((2, 2), dtype=bool),
        np.array([["a", "b"], ["c", "d"]]),
        np.array([[b"a", b"b"], [b"c", b"d"]]),
    ],
)
def test_rejects_unsupported_non_numeric_dtype(unsupported_array):
    coordinator = FederatedCoordinator(
        initial_parameters=[np.zeros((2, 2), dtype=np.float32)],
        accept_failures=False,
    )
    before = _snapshot_params(coordinator)
    results = [(MockClientProxy("c1"), _make_fit_res([unsupported_array], 5))]

    params_agg, _ = coordinator.aggregate_fit(server_round=1, results=results, failures=[])
    assert params_agg is None
    _assert_params_unchanged(coordinator, before)


def test_validation_rejects_object_dtype_directly():
    object_array = np.array([[None, None], [None, None]], dtype=object)
    with pytest.raises(ValueError, match="unsupported dtype"):
        validate_tensor_list([object_array], [np.zeros((2, 2), dtype=np.float32)])
    with pytest.raises(ValueError, match="unsupported dtype"):
        validate_client_update("c1", [object_array], 5, [np.zeros((2, 2), dtype=np.float32)])


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_values(bad_value):
    coordinator = FederatedCoordinator(
        initial_parameters=[np.zeros((2, 2), dtype=np.float32)],
        accept_failures=False,
    )
    before = _snapshot_params(coordinator)
    delta = np.zeros((2, 2), dtype=np.float32)
    delta[0, 1] = bad_value
    results = [(MockClientProxy("c1"), _make_fit_res([delta], 5))]

    params_agg, _ = coordinator.aggregate_fit(server_round=1, results=results, failures=[])
    assert params_agg is None
    _assert_params_unchanged(coordinator, before)


@pytest.mark.parametrize("bad_examples", [0, -1, -10, 1.5, True, "4"])
def test_rejects_invalid_sample_counts(bad_examples):
    coordinator = FederatedCoordinator(
        initial_parameters=[np.zeros((2, 2), dtype=np.float32)],
        accept_failures=False,
    )
    before = _snapshot_params(coordinator)
    results = [(MockClientProxy("c1"), _make_fit_res([np.ones((2, 2), dtype=np.float32)], bad_examples))]

    params_agg, _ = coordinator.aggregate_fit(server_round=1, results=results, failures=[])
    assert params_agg is None
    _assert_params_unchanged(coordinator, before)


def test_aborts_on_failures_when_accept_failures_false():
    coordinator = FederatedCoordinator(
        initial_parameters=[np.zeros((2, 2), dtype=np.float32)],
        accept_failures=False,
    )
    before = _snapshot_params(coordinator)
    results = [(MockClientProxy("c1"), _make_fit_res([np.ones((2, 2), dtype=np.float32)], 4))]

    params_agg, _ = coordinator.aggregate_fit(
        server_round=1, results=results, failures=[RuntimeError("client crashed")]
    )
    assert params_agg is None
    _assert_params_unchanged(coordinator, before)


def test_aggregates_valid_updates_after_failure_when_accept_failures_true():
    coordinator = FederatedCoordinator(
        initial_parameters=[np.zeros((2, 2), dtype=np.float32)],
        accept_failures=True,
    )
    results = [
        (MockClientProxy("c1"), _make_fit_res([np.full((2, 2), 2.0, dtype=np.float32)], 5)),
    ]

    params_agg, _ = coordinator.aggregate_fit(
        server_round=1, results=results, failures=[RuntimeError("client crashed")]
    )
    assert params_agg is not None
    np.testing.assert_allclose(
        coordinator.global_parameters[0], np.full((2, 2), 2.0, dtype=np.float32)
    )


def test_aborts_when_no_valid_updates_remain():
    coordinator = FederatedCoordinator(
        initial_parameters=[np.zeros((2, 2), dtype=np.float32)],
        accept_failures=True,
    )
    before = _snapshot_params(coordinator)
    results = [
        (MockClientProxy("c1"), _make_fit_res([np.full((2, 2), np.nan, dtype=np.float32)], 5)),
        (MockClientProxy("c2"), _make_fit_res([np.ones((2, 2), dtype=np.float32)], 0)),
    ]

    params_agg, _ = coordinator.aggregate_fit(server_round=1, results=results, failures=[])
    assert params_agg is None
    _assert_params_unchanged(coordinator, before)


def test_zero_total_weight_rejected_by_validation():
    validation = validate_round_results(
        results=[
            (MockClientProxy("c1"), _make_fit_res([np.ones((2, 2), dtype=np.float32)], 0)),
        ],
        failures=[],
        global_parameters=[np.zeros((2, 2), dtype=np.float32)],
        accept_failures=True,
    )
    assert validation.should_abort is True
    assert validation.total_examples == 0


def test_valid_updates_aggregate_after_rejected_update_when_accept_failures_true():
    coordinator = FederatedCoordinator(
        initial_parameters=[np.full((2, 2), 1.0, dtype=np.float32)],
        accept_failures=True,
    )
    results = [
        (MockClientProxy("bad_nan"), _make_fit_res([np.full((2, 2), np.nan, dtype=np.float32)], 100)),
        (MockClientProxy("valid_1"), _make_fit_res([np.full((2, 2), 2.0, dtype=np.float32)], 1)),
        (MockClientProxy("valid_2"), _make_fit_res([np.full((2, 2), 4.0, dtype=np.float32)], 3)),
    ]

    params_agg, _ = coordinator.aggregate_fit(server_round=1, results=results, failures=[])
    assert params_agg is not None
    # valid delta = (1*2 + 3*4)/4 = 3.5 -> global = 1.0 + 3.5 = 4.5
    np.testing.assert_allclose(
        coordinator.global_parameters[0], np.full((2, 2), 4.5, dtype=np.float32)
    )


def test_valid_updates_aborted_after_rejected_update_when_accept_failures_false():
    coordinator = FederatedCoordinator(
        initial_parameters=[np.full((2, 2), 1.0, dtype=np.float32)],
        accept_failures=False,
    )
    before = _snapshot_params(coordinator)
    results = [
        (MockClientProxy("bad_nan"), _make_fit_res([np.full((2, 2), np.nan, dtype=np.float32)], 10)),
        (MockClientProxy("valid_1"), _make_fit_res([np.full((2, 2), 2.0, dtype=np.float32)], 10)),
    ]

    params_agg, _ = coordinator.aggregate_fit(server_round=1, results=results, failures=[])
    assert params_agg is None
    _assert_params_unchanged(coordinator, before)


def test_global_parameters_unchanged_on_aggregation_calculation_failure(monkeypatch):
    coordinator = FederatedCoordinator(
        initial_parameters=[np.full((2, 2), 3.0, dtype=np.float32)],
        accept_failures=True,
    )
    before = _snapshot_params(coordinator)

    def broken_aggregate(_weights_results):
        raise RuntimeError("synthetic aggregation failure")

    monkeypatch.setattr(strategy_module, "aggregate", broken_aggregate)

    results = [
        (MockClientProxy("c1"), _make_fit_res([np.ones((2, 2), dtype=np.float32)], 5)),
    ]
    params_agg, _ = coordinator.aggregate_fit(server_round=1, results=results, failures=[])
    assert params_agg is None
    _assert_params_unchanged(coordinator, before)
