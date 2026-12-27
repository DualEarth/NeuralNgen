"""Extract optimization counts and balance checks without streamflow skill scores."""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
COLUMNS = [
    "updates",
    "grad_norm_max",
    "clipped_updates",
    "zero_gradient_updates",
    "zero_runoff_basin_windows",
    "max_abs_balance_m3",
    "epoch",
    "routing_device",
    "learning_rate",
]


def main():
    path = HERE.parent / "runs/coast_30_pair/history.csv"
    history = pd.read_csv(path, float_precision="round_trip")
    if history.epoch.tolist() != list(range(1, 31)):
        raise ValueError("Expected exactly 30 completed epochs of the two-river fit")
    if not ((history.updates == 209) & (history.routing_device == "cuda:0")).all():
        raise ValueError("Unexpected update count or routing backend")
    history[COLUMNS].to_csv(HERE / "data/optimization.csv", index=False)


if __name__ == "__main__":
    main()
