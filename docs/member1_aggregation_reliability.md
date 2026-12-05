# Member 1: Server-Side Reliability and Aggregation Validation

**Branch:** `member1/orchestration-reliability`  
**Scope:** Task 3 — Pre-Aggregation Validation, Failure Handling, and Transactional Global Updates  

---

## 1. Validation Module & Public Interfaces

Implemented in [`server/aggregation_validation.py`](../server/aggregation_validation.py):

- **`ValidatedClientUpdate`**: Dataclass (`client_id`, `delta`, `num_examples`).
- **`RejectedClientUpdate`**: Dataclass (`client_id`, `reason`).
- **`RoundValidationResult`**: Dataclass (`should_abort`, `abort_reason`, `valid_updates`, `rejected_updates`, `total_examples`).
- **`is_supported_numeric_dtype(dtype)`**: Accepts real floating-point (`np.floating`) and integer (`np.integer`) NumPy dtypes; rejects `bool`, `complex`, `str`/`bytes`, `object`, `void`, etc.
- **`are_dtypes_compatible(client_dtype, global_dtype)`**: Requires both dtypes to be supported numeric dtypes of the same numeric kind (`floating` with `floating`, `integer` with `integer`) and safely castable (`np.can_cast(client_dtype, global_dtype, casting="safe")`).
- **`validate_num_examples(num_examples)`**: Requires strictly positive `int`/`np.integer` (rejects `0`, negative values, `bool`, `float`, `str`, `None`).
- **`validate_tensor_list(tensors, reference_tensors, label="client update")`**: Verifies tensor count, exact shapes, supported numeric dtypes, dtype compatibility, and finiteness (`np.all(np.isfinite(tensor))`, rejecting `NaN`, `+inf`, `-inf`).
- **`validate_client_update(client_id, delta_ndarrays, num_examples, global_parameters)`**: Combines sample count and tensor validation for a single client.
- **`validate_round_results(results, failures, global_parameters, accept_failures)`**: Validates all round responses and failure records before aggregation.

---

## 2. Supported Tensor Dtypes & Compatibility Policy

- **Supported dtypes:** Real floating-point (`float16`, `float32`, `float64`, etc.) and integer (`int8`..`int64`, `uint8`..`uint64`) dtypes.
- **Rejected dtypes:** `bool`, `complex64`/`complex128`, string/bytes, `object`, and structured dtypes.
- **Compatibility:** Client delta tensors must have the same numeric kind as the global parameter tensor and be safely castable to the global parameter's dtype (preventing silent precision loss such as `float64 -> float32` or mixed `int -> float` promotion).

---

## 3. Client Failure Handling

- **`accept_failures=False`:** Any Flower-reported failure in `failures` OR any invalid client update in `results` aborts the round immediately without modifying `self.global_parameters`.
- **`accept_failures=True`:** Failed clients and invalid updates are rejected and excluded; remaining valid updates are aggregated if at least one valid update with `total_examples > 0` remains. Otherwise, the round aborts safely.

---

## 4. Transactional Global Update Flow

In [`server/strategy.py`](../server/strategy.py) (`FederatedCoordinator.aggregate_fit`):

1. **Receive Client Results** (`results`, `failures`).
2. **Validate All Relevant Updates** (`validate_round_results`). Abort (`return None, {}`) on failure policy violation or zero valid updates.
3. **Calculate Weighted Aggregated Delta** into a temporary array (`aggregate(weights_results)`).
4. **Calculate Candidate Global Parameters** into temporary arrays (`np.asarray(g + d, dtype=g.dtype)`).
5. **Validate Candidate Parameters** (`validate_tensor_list(candidate_parameters, self.global_parameters, label="candidate global parameters")`).
6. **Commit New Global Parameters** (`self.global_parameters = [np.array(p, copy=True) for p in candidate_parameters]`).

If any step (1–5) fails or raises an exception, `self.global_parameters` remains bit-for-bit unchanged.

---

## 5. Test Cases & Results

Executed `.venv/bin/python -m pytest tests/ -v`:
- **70 passed, 3 warnings in 4.75s** across `tests/test_client.py`, `tests/test_coordinator.py`, `tests/test_experiment_config.py`, `tests/test_experiment_data_and_trainer.py`, `tests/test_experiment_runner.py`, and `tests/test_llm_trainer.py`.
- Coordinator validation tests in [`tests/test_coordinator.py`](../tests/test_coordinator.py) verify 2- and 3-client weighted aggregation, multi-round updates, tensor count/shape/dtype/non-finite/sample-count rejections, `accept_failures=True/False` policies, calculation failure rollback, and `np.testing.assert_array_equal` invariance of `global_parameters` on aborted rounds.

---

## 6. Integration Notes for Future Privacy-Protected Updates

Member 3's privacy-protected client updates (e.g., clipped or noisy floating-point deltas) will pass `FederatedCoordinator` validation as long as they preserve tensor count, tensor shapes, finite values, compatible floating-point dtypes, and positive integer `num_examples`. No formal privacy guarantees are claimed by this validation layer.
