"""Reusable server-side validation for federated client updates and candidate parameters."""

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
from flwr.common import FitRes, parameters_to_ndarrays
from flwr.server.client_proxy import ClientProxy


@dataclass(frozen=True)
class ValidatedClientUpdate:
    """A validated client delta update ready for weighted aggregation."""

    client_id: str
    delta: List[np.ndarray]
    num_examples: int


@dataclass(frozen=True)
class RejectedClientUpdate:
    """Record of a client update rejected during pre-aggregation validation."""

    client_id: str
    reason: str


@dataclass(frozen=True)
class RoundValidationResult:
    """Outcome of validating all client responses and failures for a round."""

    should_abort: bool
    abort_reason: Optional[str]
    valid_updates: List[ValidatedClientUpdate]
    rejected_updates: List[RejectedClientUpdate]
    total_examples: int


def is_supported_numeric_dtype(dtype: np.dtype) -> bool:
    """Return True for real floating-point or integer NumPy dtypes (excluding bool/complex/object)."""
    np_dtype = np.dtype(dtype)
    if np_dtype == np.dtype(bool) or np.issubdtype(np_dtype, np.bool_):
        return False
    return bool(
        np.issubdtype(np_dtype, np.floating) or np.issubdtype(np_dtype, np.integer)
    )


def are_dtypes_compatible(client_dtype: np.dtype, global_dtype: np.dtype) -> bool:
    """Check that client and global dtypes are supported, same numeric kind, and safely castable."""
    c_dtype = np.dtype(client_dtype)
    g_dtype = np.dtype(global_dtype)
    if not (is_supported_numeric_dtype(c_dtype) and is_supported_numeric_dtype(g_dtype)):
        return False

    c_is_float = np.issubdtype(c_dtype, np.floating)
    g_is_float = np.issubdtype(g_dtype, np.floating)
    if c_is_float != g_is_float:
        return False

    return bool(np.can_cast(c_dtype, g_dtype, casting="safe"))


def validate_num_examples(num_examples: Any) -> int:
    """Validate that num_examples is a strictly positive integer (excluding booleans)."""
    if isinstance(num_examples, bool) or not isinstance(num_examples, (int, np.integer)):
        raise ValueError(
            f"Invalid num_examples={num_examples!r}; expected strictly positive integer."
        )
    value = int(num_examples)
    if value <= 0:
        raise ValueError(
            f"Invalid num_examples={value}; must be greater than 0."
        )
    return value


def validate_tensor_list(
    tensors: Sequence[np.ndarray],
    reference_tensors: Sequence[np.ndarray],
    label: str = "client update",
) -> List[np.ndarray]:
    """Validate tensor count, shapes, numeric dtypes, and finiteness against reference tensors."""
    if len(tensors) != len(reference_tensors):
        raise ValueError(
            f"{label} tensor count mismatch: expected {len(reference_tensors)}, "
            f"got {len(tensors)}."
        )

    validated: List[np.ndarray] = []
    for idx, (tensor, ref) in enumerate(zip(tensors, reference_tensors)):
        if not isinstance(tensor, np.ndarray):
            raise ValueError(
                f"{label} tensor[{idx}] is not a numpy.ndarray: {type(tensor).__name__}."
            )
        if tensor.shape != ref.shape:
            raise ValueError(
                f"{label} tensor[{idx}] shape mismatch: expected {ref.shape}, "
                f"got {tensor.shape}."
            )
        if not is_supported_numeric_dtype(tensor.dtype):
            raise ValueError(
                f"{label} tensor[{idx}] has unsupported dtype {tensor.dtype}."
            )
        if not are_dtypes_compatible(tensor.dtype, ref.dtype):
            raise ValueError(
                f"{label} tensor[{idx}] dtype {tensor.dtype} is incompatible with "
                f"global parameter dtype {ref.dtype}."
            )
        if not np.all(np.isfinite(tensor)):
            raise ValueError(
                f"{label} tensor[{idx}] contains non-finite values (NaN or Inf)."
            )
        validated.append(tensor)

    return validated


def validate_client_update(
    client_id: str,
    delta_ndarrays: Sequence[np.ndarray],
    num_examples: Any,
    global_parameters: Sequence[np.ndarray],
) -> ValidatedClientUpdate:
    """Validate a single client's sample count and delta tensors."""
    valid_examples = validate_num_examples(num_examples)
    valid_tensors = validate_tensor_list(
        delta_ndarrays,
        global_parameters,
        label=f"client '{client_id}' update",
    )
    return ValidatedClientUpdate(
        client_id=client_id,
        delta=valid_tensors,
        num_examples=valid_examples,
    )


def validate_round_results(
    results: Sequence[Tuple[ClientProxy, FitRes]],
    failures: Sequence[Union[Tuple[ClientProxy, FitRes], BaseException]],
    global_parameters: Sequence[np.ndarray],
    accept_failures: bool,
) -> RoundValidationResult:
    """Validate all client results and failures for a federated round."""
    if failures and not accept_failures:
        return RoundValidationResult(
            should_abort=True,
            abort_reason=f"Received {len(failures)} client failure(s) with accept_failures=False.",
            valid_updates=[],
            rejected_updates=[],
            total_examples=0,
        )

    if not results:
        return RoundValidationResult(
            should_abort=True,
            abort_reason="No client results received.",
            valid_updates=[],
            rejected_updates=[],
            total_examples=0,
        )

    valid_updates: List[ValidatedClientUpdate] = []
    rejected_updates: List[RejectedClientUpdate] = []

    for idx, (client_proxy, fit_res) in enumerate(results):
        client_id = getattr(client_proxy, "cid", None) or f"client_{idx + 1}"
        try:
            delta_ndarrays = parameters_to_ndarrays(fit_res.parameters)
            validated = validate_client_update(
                client_id=str(client_id),
                delta_ndarrays=delta_ndarrays,
                num_examples=fit_res.num_examples,
                global_parameters=global_parameters,
            )
            valid_updates.append(validated)
        except Exception as exc:
            rejected_updates.append(
                RejectedClientUpdate(client_id=str(client_id), reason=str(exc))
            )

    if rejected_updates and not accept_failures:
        reasons = "; ".join(f"{r.client_id}: {r.reason}" for r in rejected_updates)
        return RoundValidationResult(
            should_abort=True,
            abort_reason=f"Rejected {len(rejected_updates)} invalid update(s) with accept_failures=False ({reasons}).",
            valid_updates=[],
            rejected_updates=rejected_updates,
            total_examples=0,
        )

    total_examples = sum(update.num_examples for update in valid_updates)
    if not valid_updates or total_examples <= 0:
        return RoundValidationResult(
            should_abort=True,
            abort_reason="No valid client updates with positive sample count remain.",
            valid_updates=[],
            rejected_updates=rejected_updates,
            total_examples=0,
        )

    return RoundValidationResult(
        should_abort=False,
        abort_reason=None,
        valid_updates=valid_updates,
        rejected_updates=rejected_updates,
        total_examples=total_examples,
    )
