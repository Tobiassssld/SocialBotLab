
"""Run paired multi-seed MLP experiments."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"


def validate_existing_result(
    result_path: Path,
    seed: int,
    class_weighting: str,
    args,
):
    """Ensure an existing artifact matches this experiment."""

    result = json.loads(
        result_path.read_text(encoding="utf-8")
    )

    config = result["config"]

    expected = {
        "seed": seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "hidden_dim": args.hidden_dim,
        "class_weighting": (
            None if class_weighting == "none"
            else "balanced"
        ),
    }

    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(
                f"Existing result has mismatched {key}: "
                f"{result_path}"
            )

    if config.get("device") != args.device:
        raise ValueError(
            f"Existing result uses a different device: "
            f"{result_path}"
        )

    if not result_path.with_suffix(".pt").is_file():
        raise FileNotFoundError(
            f"Checkpoint missing for {result_path}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Run paired multi-seed MLP experiments."
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 101, 202, 303, 404],
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
    )
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda",
    )

    args = parser.parse_args()

    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seed values must be unique.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        for weighting in ("none", "balanced"):
            variant = (
                "baseline"
                if weighting == "none"
                else "weighted"
            )

            output_path = (
                RESULTS_DIR
                / f"mlp_{variant}_seed{seed}.json"
            )

            if output_path.exists():
                validate_existing_result(
                    output_path,
                    seed,
                    weighting,
                    args,
                )

                print(
                    f"SKIP: {variant}, seed={seed} "
                    "(validated existing artifacts)",
                    flush=True,
                )
                continue

            print(
                f"\nRUN: {variant}, seed={seed}",
                flush=True,
            )

            command = [
                sys.executable,
                "-m",
                "experiments.train_mlp",
                "--class-weighting",
                weighting,
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--learning-rate",
                str(args.learning_rate),
                "--hidden-dim",
                str(args.hidden_dim),
                "--seed",
                str(seed),
                "--device",
                args.device,
                "--output-path",
                str(output_path),
            ]

            subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                check=True,
            )

    print("\nMulti-seed experiment batch completed.")


if __name__ == "__main__":
    main()
