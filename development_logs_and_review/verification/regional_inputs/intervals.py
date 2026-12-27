"""Check the observation timestamp within each UTC hour and mean-flow sensitivity."""

import numpy as np
import pandas as pd
from check_discharge import raw
from source_data import CLOCK, PERIODS, TMP, series, table, write


def timing(gauge):
    obs = pd.concat([raw(gauge, year) for year in range(2008, 2013)]).sort_index()
    raw_q = obs.raw.dropna()
    assert raw_q.index.is_unique
    hours = raw_q.index.floor("h")
    number = raw_q.groupby(hours).transform("size")
    positions = raw_q.groupby(hours).cumcount()
    ideal = (60 * positions == number * raw_q.index.minute) & (raw_q.index.second == 0)
    regular = ideal.groupby(hours).all().reindex(CLOCK, fill_value=False)
    offsets = (
        pd.Series(raw_q.index.minute.to_numpy(), index=hours)
        .groupby(level=0)
        .mean()
        .reindex(CLOCK)
    )
    counts = raw_q.groupby(hours).size().reindex(CLOCK, fill_value=0)
    rebuilt = raw_q.groupby(hours).mean().reindex(CLOCK)
    endpoints = raw_q.reindex(CLOCK)
    # A uniform within-hour series q0,...,q(n-1) has right endpoint qn.
    # The integrated linear interpolant has mean QObs+(qn-q0)/(2*n).
    integrated = (rebuilt + (endpoints.shift(-1) - endpoints) / (2 * counts)).where(
        regular
    )
    source = series(gauge).obs
    rows = []
    for label, (start, stop) in PERIODS.items():
        mask = (CLOCK >= start) & (CLOCK < stop) & source.notna() & rebuilt.notna()
        # Endpoints used for a comparison must belong to the same study period.
        ok = mask & integrated.notna() & (CLOCK + pd.Timedelta(hours=1) < stop)
        err = integrated[ok] - source[ok]
        np.testing.assert_allclose(source[mask], rebuilt[mask], atol=5e-12)
        observed = source[ok]
        rows.append(
            {
                "gauge": gauge,
                "period": label,
                "paired": mask.sum(),
                "regular_with_endpoints": ok.sum(),
                "single_reading": (mask & (counts == 1)).sum(),
                "two_readings": (mask & (counts == 2)).sum(),
                "four_readings": (mask & (counts == 4)).sum(),
                "more_than_four": (mask & (counts > 4)).sum(),
                "mean_position_min": offsets[mask].mean(),
                "mean_offset_from_mid_min": offsets[mask].mean() - 30,
                "median_position_min": offsets[mask].median(),
                "regular_nse": 1 - err.pow(2).mean() / observed.var(ddof=0),
                "regular_rmse_m3s": np.sqrt(err.pow(2).mean()),
                "regular_volume_pct": 100 * err.sum() / observed.sum(),
                "peak_change_pct": 100 * (integrated[ok].max() / observed.max() - 1),
            }
        )
    np.savez(TMP / f"{gauge}_integrated.npz", observed=integrated.to_numpy())
    return rows


if __name__ == "__main__":
    data = []
    for g in table("sources.csv").gauge:
        data.extend(timing(g))
    write(data, "sampling.csv")
