"""Extract training-window counts from the 14 original per-divide audit tables."""

import argparse
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
RUN = BASE.parent / "runs/ngiab_regional_v1"
OUTPUT = BASE / "data/ngiab/signal_windows.csv"


def collect():
    stations = pd.read_csv(BASE / "data/ngiab/stations.csv").query('role == "train"')
    networks = stations.set_index("outlet").divides.sort_index()
    frames = []
    for number in range(1, 15):
        frame = pd.read_csv(RUN / f"training_signal-{number:03d}.csv")
        if not frame.groupby("gauge_id").size().equals(networks):
            raise ValueError(f"Network membership differs in pass {number}")
        if frame.divide_id.duplicated().any() or frame.isna().any().any():
            raise ValueError(f"Duplicate or incomplete record in pass {number}")
        if not (
            frame.observed_windows.between(1, 209)
            & frame.signal_windows.between(0, frame.observed_windows)
            & frame.positive_signal_windows.between(0, frame.signal_windows)
        ).all():
            raise ValueError(f"Invalid window counts in pass {number}")
        keys = frame[["gauge_id", "divide_id", "observed_windows"]]
        if not frames:
            frames.append(keys)
        elif not frames[0].equals(keys):
            raise ValueError(
                f"Divide order or observation mask changed in pass {number}"
            )
        frames.append(frame.positive_signal_windows.rename(f"pass_{number:02d}"))
    return pd.concat(frames, axis=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the bundled copy")
    table = collect()
    if parser.parse_args().check:
        pd.testing.assert_frame_equal(table, pd.read_csv(OUTPUT))
    else:
        table.to_csv(OUTPUT, index=False)
    print(
        f"Verified {len(table)} divides across 14 passes and {table.gauge_id.nunique()} gauges."
    )
