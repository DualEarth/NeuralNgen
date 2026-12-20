# src/neuralngen/utils/plot_batches.py

import argparse
import random
from itertools import islice
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from neuralngen.dataset import dataset_class
from neuralngen.dataset.batches import batches
from neuralngen.utils import Config


def create_run_dir(cfg):
    run_dir = Path(cfg.output_dir) / f"{cfg.experiment_name}_plotsample"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Created run directory: {run_dir}")
    return run_dir


def plot_batch_with_raw(batch, raw_targets_batch, cfg, batch_idx, run_dir, scaler_dict):
    """
    Plots raw and scaled target variables for one batch, all in one figure.
    Also prints out a direct comparison for the first site and first variable.
    """
    y = batch["y"].cpu().numpy()  # [B, T, Dout]
    num_sites, T, Dout = y.shape
    target_var_names = cfg.target_variables

    time_axis = np.arange(T)
    plot_dir = run_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # === PRINT COMPARISON ===
    print(
        "\n[SCALING COMPARISON PRINT] First site, first variable, first 10 time steps:"
    )
    site = 0
    var_idx = 0
    var_name = target_var_names[var_idx]
    mean = scaler_dict[var_name]["mean"]
    std = scaler_dict[var_name]["std"] or 1.0

    print(f"Variable: {var_name}")
    print("Raw values:    ", np.round(raw_targets_batch[site, :10, var_idx], 5))
    print("Scaled values: ", np.round(y[site, :10, var_idx], 5))
    print("Scaler mean:   ", mean)
    print("Scaler std:    ", std)
    print(
        "Manual z-score:",
        np.round((raw_targets_batch[site, :10, var_idx] - mean) / std, 5),
    )
    print("-" * 50)

    fig, axs = plt.subplots(Dout, 2, figsize=(14, Dout * 3), sharex=True)
    if Dout == 1:
        axs = np.array([axs])  # ensure 2D

    for i_var, var_name in enumerate(target_var_names):
        # Left: Pre-scaled (physical units)
        for i_site in range(num_sites):
            axs[i_var, 0].plot(
                time_axis,
                raw_targets_batch[i_site, :, i_var],
                color="lightgrey",
                linewidth=0.5,
                alpha=0.7,
            )
        mean_raw = np.nanmean(raw_targets_batch[:, :, i_var], axis=0)
        axs[i_var, 0].plot(
            time_axis, mean_raw, color="green", linewidth=2, label="Mean (raw)"
        )
        axs[i_var, 0].set_title(f"{var_name} (Original units)")
        axs[i_var, 0].set_ylabel(var_name)
        axs[i_var, 0].legend()

        # Right: Scaled target
        for i_site in range(num_sites):
            axs[i_var, 1].plot(
                time_axis,
                y[i_site, :, i_var],
                color="lightgrey",
                linewidth=0.5,
                alpha=0.7,
            )
        mean_scaled = np.nanmean(y[:, :, i_var], axis=0)
        axs[i_var, 1].plot(
            time_axis, mean_scaled, color="blue", linewidth=2, label="Mean (scaled)"
        )
        axs[i_var, 1].set_title(f"{var_name} (Scaled for model)")
        axs[i_var, 1].set_ylabel(var_name)
        axs[i_var, 1].legend()

    for ax in axs[-1, :]:
        ax.set_xlabel("Time step")

    plt.suptitle(f"Batch {batch_idx} - Raw vs Scaled Targets", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    fig_path = plot_dir / f"batch_{batch_idx}_raw_vs_scaled_targets.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved raw vs scaled target plot to {fig_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--num_batches",
        type=int,
        default=2,
        help="How many batches to plot.",
    )
    args = parser.parse_args()

    # Load config
    cfg = Config(Path(args.config))

    # Create run dir
    run_dir = create_run_dir(cfg)

    random.seed(cfg.seed)
    dataset = dataset_class(cfg)(cfg, period="train", run_dir=run_dir, keep_raw=True)
    if not dataset:
        raise ValueError("No samples for plotting")
    stream = batches(
        dataset,
        getattr(cfg, "batch_mode", "spatial"),
        persistent=getattr(cfg, "persistent_state", False),
        shuffle=True,
        stride=getattr(cfg, "train_stride", None),
    )
    for idx, batch in enumerate(islice(stream, args.num_batches)):
        raw = np.stack(
            [
                dataset.targets_raw[r["gauge_id"]].loc[r["dates"]].values
                for r in batch["x_info"]
            ]
        )
        plot_batch_with_raw(batch, raw, cfg, idx, run_dir, dataset.target_scalers)


if __name__ == "__main__":
    main()
