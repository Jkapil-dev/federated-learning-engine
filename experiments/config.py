"""Validated experiment configuration and result structures."""

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

MIN_CLIENTS = 2
MAX_CLIENTS = 5
SUPPORTED_MODES = ("synthetic",)
EXPERIMENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_client_dataset_sizes(raw: Union[str, Sequence[int]]) -> Tuple[int, ...]:
    """Parse and validate client dataset sizes from a CSV string or integer sequence."""
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",") if part.strip() != ""]
        if not parts:
            raise ValueError("client_dataset_sizes must not be empty.")
        parsed: List[int] = []
        for part in parts:
            try:
                value = int(part)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid client dataset size '{part}'; expected positive integer."
                ) from exc
            parsed.append(value)
        return tuple(parsed)

    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        if not raw:
            raise ValueError("client_dataset_sizes must not be empty.")
        parsed = []
        for item in raw:
            if not _is_strict_int(item):
                raise ValueError(
                    f"Invalid client dataset size {item!r}; expected integer."
                )
            parsed.append(int(item))
        return tuple(parsed)

    raise ValueError(
        "client_dataset_sizes must be a comma-separated string or a sequence of integers."
    )


@dataclass(frozen=True)
class ExperimentConfig:
    """Validated configuration for a configurable federated experiment."""

    num_clients: int = 2
    num_rounds: int = 3
    seed: int = 42
    client_dataset_sizes: Union[Tuple[int, ...], Sequence[int], str] = (2, 4)
    local_epochs: int = 10
    learning_rate: float = 0.5
    experiment_id: str = "exp_001"
    output_dir: Union[str, Path] = "outputs"
    mode: str = "synthetic"

    def __post_init__(self) -> None:
        if not _is_strict_int(self.num_clients) or not (
            MIN_CLIENTS <= self.num_clients <= MAX_CLIENTS
        ):
            raise ValueError(
                f"num_clients must be an integer between {MIN_CLIENTS} and {MAX_CLIENTS}, "
                f"got {self.num_clients!r}."
            )

        if not _is_strict_int(self.num_rounds) or self.num_rounds <= 0:
            raise ValueError(
                f"num_rounds must be a positive integer, got {self.num_rounds!r}."
            )

        if not _is_strict_int(self.seed) or self.seed < 0:
            raise ValueError(
                f"seed must be a non-negative integer, got {self.seed!r}."
            )

        sizes = parse_client_dataset_sizes(self.client_dataset_sizes)
        if len(sizes) != self.num_clients:
            raise ValueError(
                f"client_dataset_sizes length ({len(sizes)}) must match "
                f"num_clients ({self.num_clients})."
            )
        if any(size <= 0 for size in sizes):
            raise ValueError(
                f"All client_dataset_sizes must be positive integers, got {sizes}."
            )
        object.__setattr__(self, "client_dataset_sizes", sizes)

        if not _is_strict_int(self.local_epochs) or self.local_epochs <= 0:
            raise ValueError(
                f"local_epochs must be a positive integer, got {self.local_epochs!r}."
            )

        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, (int, float))
            or not math.isfinite(float(self.learning_rate))
            or float(self.learning_rate) <= 0.0
        ):
            raise ValueError(
                f"learning_rate must be a positive finite number, got {self.learning_rate!r}."
            )
        object.__setattr__(self, "learning_rate", float(self.learning_rate))

        if (
            not isinstance(self.experiment_id, str)
            or not EXPERIMENT_ID_PATTERN.match(self.experiment_id)
        ):
            raise ValueError(
                "experiment_id must be 1-64 characters matching "
                f"^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$, got {self.experiment_id!r}."
            )

        if isinstance(self.output_dir, str):
            if not self.output_dir.strip() or "\x00" in self.output_dir:
                raise ValueError(f"Invalid output_dir: {self.output_dir!r}.")
            out_path = Path(self.output_dir)
        elif isinstance(self.output_dir, Path):
            if not str(self.output_dir).strip() or "\x00" in str(self.output_dir):
                raise ValueError(f"Invalid output_dir: {self.output_dir!r}.")
            out_path = self.output_dir
        else:
            raise ValueError(
                f"output_dir must be a string or Path, got {type(self.output_dir).__name__}."
            )
        object.__setattr__(self, "output_dir", out_path)

        if self.mode not in SUPPORTED_MODES:
            raise ValueError(
                f"Unsupported mode {self.mode!r}; supported modes: {SUPPORTED_MODES}."
            )

    @property
    def client_dataset_sizes_str(self) -> str:
        """Return comma-separated client dataset sizes for Flower run_config."""
        return ",".join(str(size) for size in self.client_dataset_sizes)

    def to_run_config(
        self, telemetry_dir: Optional[Union[str, Path]] = None
    ) -> Dict[str, Any]:
        """Return Flower run_config key-value mapping matching pyproject.toml."""
        return {
            "num-server-rounds": self.num_rounds,
            "num-clients": self.num_clients,
            "seed": self.seed,
            "client-dataset-sizes": self.client_dataset_sizes_str,
            "local-epochs": self.local_epochs,
            "learning-rate": self.learning_rate,
            "mode": self.mode,
            "experiment-id": self.experiment_id,
            "telemetry-dir": str(Path(telemetry_dir).resolve()) if telemetry_dir else "",
        }

    def to_toml(self) -> str:
        """Serialize the resolved configuration as TOML."""
        sizes_list = ", ".join(str(size) for size in self.client_dataset_sizes)
        lines = [
            f'experiment_id = "{self.experiment_id}"',
            f'mode = "{self.mode}"',
            f"num_clients = {self.num_clients}",
            f"num_rounds = {self.num_rounds}",
            f"seed = {self.seed}",
            f"client_dataset_sizes = [{sizes_list}]",
            f"local_epochs = {self.local_epochs}",
            f"learning_rate = {self.learning_rate}",
            f'output_dir = "{self.output_dir.as_posix()}"',
        ]
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class ExperimentResult:
    """Execution summary returned by run_experiment."""

    experiment_id: str
    output_dir: Path
    resolved_config_path: Path
    log_path: Path
    command: List[str]
    returncode: int
    success: bool
    stdout: str
    stderr: str
    error_message: Optional[str] = None
    events_path: Optional[Path] = None
    summary_path: Optional[Path] = None
