#!/usr/bin/env python3
"""Run the ten computational programs and verify the figure labels."""
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROGRAMS = ("stationary", "convex", "bounds", "thresholds", "prescribed",
            "inversion", "samemeans", "stability", "extensions", "figures")


def main():
    env = os.environ.copy()
    # Limit parallelism for the many short matrix products on laptops.
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    env.pop("PYTHONOPTIMIZE", None)
    for name in PROGRAMS:
        print(f"\n--- {name}.py ---", flush=True)
        result = subprocess.run(
            [sys.executable, "-B", str(HERE / (name + ".py"))],
            env=env, check=True, text=True,
            stdout=subprocess.PIPE if name == "figures" else None,
        )
        if name == "figures":
            labels = [line.split()[0] for line in result.stdout.splitlines()]
            if labels != "BM BZ BP SA MA SB MB DA DB GD".split():
                raise RuntimeError(f"Unexpected figure output: {labels}")
            print("Generated all ten coordinate lists.")
    print("\nAll programs completed successfully.")


if __name__ == "__main__":
    main()
