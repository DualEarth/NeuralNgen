"""Summarize saved direction cosines with paired, descriptive comparisons."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def summarize(rows, key):
    reference = rows.loc[rows.arm.eq("residual")].set_index(key).sort_index()
    for arm, group in rows.groupby("arm", sort=False):
        compare = group.set_index(key).sort_index()
        assert reference.index.is_unique and compare.index.equals(reference.index)
        result = {
            "arm": arm,
            "n": len(group),
            "norm_ratio": (compare.norm / reference.norm).median(),
            "cos_residual": compare.cos_residual.median(),
        }
        for metric in ("local", "contrast", "fixed_mean"):
            field = f"cos_{metric}"
            if field in group:
                effect = compare[field] - reference[field]
                assert np.isfinite(effect).all()
                result[field] = compare[field].median()
                result[f"delta_{metric}"] = effect.median()
                result[f"wins_{metric}"] = (effect > 0).sum()
                result[f"positive_{metric}"] = (compare[field] > 0).sum()
        if key == "gauge":
            result["positive_divides"] = compare.local_positive.sum()
            result["divides"] = compare.divides.sum()
            fraction = compare.fixed_mean_energy_fraction
            assert fraction.between(0, 1).all()
            result["fixed_mean_energy_fraction"] = fraction.median()
        yield result


def main():
    for name, key in (("weights", "week"), ("depth", "gauge")):
        rows = []
        for checkpoint in (25, 100):
            frame = pd.read_csv(HERE / f"{name}_{checkpoint}.csv", dtype={"gauge": str})
            if key == "week":
                frame["target"] = "hydraulic"
            for target, group in frame.groupby("target"):
                for row in summarize(group, key):
                    rows.append({"checkpoint": checkpoint, "target": target, **row})
        result = pd.DataFrame(rows)
        result.to_csv(HERE / f"{name}_summary.csv", index=False, float_format="%.9g")
        print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
