"""Locate the first contributing hours and pair labels with the fixed-weight test."""

import numpy as np
import pandas as pd
from panels import HERE
from preflight import prepare

from neuralngen.distributed.training import _training_windows


def main():
    data = prepare()
    windows = _training_windows(data[0].train)
    base = pd.read_csv(
        HERE / "whole_calendar.csv", parse_dates=["first_target", "last_target"]
    )
    rates = pd.read_csv(HERE / "whole_divides.csv", dtype={"gauge_id": str})
    assert len(base) == len(windows) == 522
    for cut, row in zip(windows, base.itertuples(), strict=True):
        assert data[0].domain.times[cut.start] == row.first_target
        assert data[0].domain.times[cut.stop - 1] == row.last_target
    counts = []
    details = []
    for s in data:
        g = s.camels_source["gauge_id"]
        present = s.observed[0].isfinite().numpy()
        labels = np.array([int(present[cut].sum()) for cut in windows])
        first = np.flatnonzero(labels)[0] + 1
        dates = s.domain.times[s.train][present[s.train]]
        assert len(dates) == int(labels.sum())
        subset = rates[rates.gauge_id == g]
        assert len(subset) == len(s.domain.network)
        assert subset.first_observed_window.eq(first).all()
        assert subset.observed_windows.eq((labels > 0).sum()).all()
        counts.append(labels)
        details.append(
            {
                "gauge": g,
                "divides": len(subset),
                "hours": len(dates),
                "first_label": dates[0],
                "last_label": dates[-1],
                "first_observed_window": int(first),
                "observed_windows": int((labels > 0).sum()),
            }
        )
    d = pd.DataFrame(details)
    table = np.stack(counts)
    base["labeled_gauges"] = (table > 0).sum(0)
    base["labeled_hours"] = table.sum(0)
    assert d.hours.sum() == 3291584
    print(base.labeled_gauges.agg(["min", "max"]).to_string())
    print(d.loc[d.hours.idxmin()].to_string())
    d.to_csv(HERE / "gauge_support.csv", index=False)
    base.to_csv(HERE / "window_support.csv", index=False)


if __name__ == "__main__":
    main()
