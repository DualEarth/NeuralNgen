"""Diagnose timing conventions using other archived hourly weather products."""

import numpy as np
from source_data import CAMELS, PERIODS, TMP, read_archive, series, table, write


def paired_lags(x, y):
    """Correlate x(t) versus y(t+lag) at the same interior hours."""
    assert np.isfinite(x).all() and np.isfinite(y).all()
    base = x.to_numpy()
    other = y.to_numpy()
    cor = {
        lag: np.corrcoef(base[12:-12], other[12 + lag : len(x) - 12 + lag])[0, 1]
        for lag in range(-12, 13)
    }
    assert np.isfinite(list(cor.values())).all()
    best = max(cor, key=cor.get)
    return {
        "lag_h": best,
        "r_best": cor[best],
        "r_minus1": cor[-1],
        "r_zero": cor[0],
        "r_plus1": cor[1],
    }


def check(g):
    a = series(g.gauge)
    path = CAMELS / f"hourly/nldas_hourly/{g.gauge}_hourly_nldas.csv"
    nldas = (
        read_archive(
            path, "date", ["total_precipitation", "temperature", "shortwave_radiation"]
        )
        if path.exists()
        else None
    )
    recent = read_archive(
        CAMELS / f"hourly/aorc_hourly_2010_2024/{g.gauge}_2010_to_2024_agg_rounded.csv",
        "time",
        ["APCP_surface", "TMP_2maboveground", "DSWRF_surface"],
    )
    ref = (
        nldas.total_precipitation.to_numpy()
        if nldas is not None
        else np.full(len(a), np.nan)
    )
    np.savez(
        TMP / f"{g.gauge}_references.npz",
        other=recent.APCP_surface.to_numpy(),
        nldas=ref,
    )
    rows = []
    for period, (lo, hi) in PERIODS.items():
        idx = (a.index >= lo) & (a.index < hi)
        x = a.loc[idx]
        present = idx & (a.index >= "2010-01-01")
        other = recent.loc[present]
        d = a.loc[present, ["p", "t", "sw"]].to_numpy() - other.to_numpy()
        solar_noon = 12 - g.gauge_lon / 15
        # Circular clock for western basins, centroid measured relative to nominal local noon.
        delta = (x.index.hour - solar_noon + 12) % 24 - 12
        good_sw = x.sw.notna().to_numpy()
        row = {
            "gauge": g.gauge,
            "period": period,
            "aorc_p_mm": x.p.sum(),
            "sw_missing": int((~good_sw).sum()),
            "aorc_sw_centroid_vs_noon_h": np.average(
                delta[good_sw], weights=x.sw[good_sw]
            ),
            "common_recent_h": len(d),
            "recent_p_max_abs_diff": np.nanmax(abs(d[:, 0])),
            "recent_t_max_abs_diff": np.nanmax(abs(d[:, 1])),
            "recent_sw_max_abs_diff": np.nanmax(abs(d[:, 2])),
        }
        assert np.isfinite(d[:, :2]).all()
        # Compare totals at several timescales using the common interval.
        old = a.loc[present]
        for window in [24, 168]:
            for label, ref_p in [
                ("recent", other.APCP_surface),
                (
                    "nldas",
                    nldas.loc[present, "total_precipitation"]
                    if nldas is not None
                    else None,
                ),
            ]:
                if ref_p is None or not np.isfinite(ref_p).all():
                    continue
                n = len(old) // window
                p1 = old.p.to_numpy()[: n * window].reshape(n, window).sum(axis=1)
                p2 = ref_p.to_numpy()[: n * window].reshape(n, window).sum(axis=1)
                row[f"{label}_r_{window}h"] = np.corrcoef(p1, p2)[0, 1]
        row["recent_p_mm"] = other.APCP_surface.sum()
        row["original_p_mm"] = old.p.sum()
        row["recent_minus_original_k"] = other.TMP_2maboveground.mean() - old.t.mean()
        for key, left, right in [
            ("recent_p", old.p, other.APCP_surface),
            (
                "recent_dt",
                old.t.diff().iloc[1:],
                other.TMP_2maboveground.diff().iloc[1:],
            ),
        ]:
            row.update({f"{key}_{k}": v for k, v in paired_lags(left, right).items()})
        if nldas is None:
            rows.append(row)
            continue
        y = nldas.loc[idx]
        row["nldas_hours"] = y.notna().all(axis=1).sum()
        if not np.isfinite(y).all().all():
            rows.append(row)
            continue
        row.update(
            {
                "nldas_p_mm": y.total_precipitation.sum(),
                "aorc_minus_nldas_c": x.t.mean() - 273.15 - y.temperature.mean(),
                "nldas_sw_centroid_vs_noon_h": np.average(
                    delta, weights=y.shortwave_radiation
                ),
            }
        )
        for key, left, right in [
            ("p", x.p, y.total_precipitation),
            ("dt", x.t.diff().iloc[1:], y.temperature.diff().iloc[1:]),
            ("sw", x.sw, y.shortwave_radiation),
        ]:
            if not np.isfinite(left).all():
                continue
            row.update({f"{key}_{k}": v for k, v in paired_lags(left, right).items()})
        rows.append(row)
    return rows


if __name__ == "__main__":
    rows = []
    for station in table("sources.csv").itertuples():
        print("Weather", station.gauge, flush=True)
        rows.extend(check(station))
    write(rows, "weather_alignment.csv")
