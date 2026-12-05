"""CLI entrypoint for launching configurable federated experiments."""

import argparse
import sys
from typing import List, Optional

from experiments.config import ExperimentConfig
from experiments.runner import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a configurable federated learning experiment using Flower."
    )
    parser.add_argument("--clients", type=int, default=2, help="Number of clients (2-5).")
    parser.add_argument("--rounds", type=int, default=3, help="Number of federated rounds.")
    parser.add_argument("--seed", type=int, default=42, help="Non-negative random seed.")
    parser.add_argument(
        "--client-dataset-sizes",
        type=str,
        default="2,4",
        help="Comma-separated dataset sizes per client (e.g. '2,4,8').",
    )
    parser.add_argument(
        "--local-epochs", type=int, default=10, help="Local training epochs per round."
    )
    parser.add_argument(
        "--learning-rate", type=float, default=0.5, help="Local optimizer learning rate."
    )
    parser.add_argument(
        "--experiment-id",
        type=str,
        default="exp_001",
        help="Unique experiment identifier.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Base output directory for experiment artifacts.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="synthetic",
        help="Execution mode (currently 'synthetic').",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = ExperimentConfig(
            num_clients=args.clients,
            num_rounds=args.rounds,
            seed=args.seed,
            client_dataset_sizes=args.client_dataset_sizes,
            local_epochs=args.local_epochs,
            learning_rate=args.learning_rate,
            experiment_id=args.experiment_id,
            output_dir=args.output_dir,
            mode=args.mode,
        )
        result = run_experiment(config)
    except (ValueError, FileExistsError, TypeError) as exc:
        print(f"Configuration/setup error: {exc}", file=sys.stderr)
        return 2

    print(f"Experiment ID: {result.experiment_id}")
    print(f"Output directory: {result.output_dir}")
    print(f"Resolved config: {result.resolved_config_path}")
    print(f"Execution log: {result.log_path}")
    print(f"Status: {'SUCCESS' if result.success else 'FAILED'} (exit code {result.returncode})")
    if result.error_message:
        print(result.error_message, file=sys.stderr)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
