"""Effect of the inconsistent flowpath areas on direct flow at 11151300."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    areas = pd.read_csv(HERE / "polygon_area.csv", dtype={"gauge": str})
    assert set(areas.loc[areas.area_warning, "gauge"]) == {"11151300"}
    areas = areas.loc[areas.gauge == "11151300"].set_index("divide")
    assert areas.area_warning.sum() == 2
    rows = []
    for epoch, step in enumerate((72, 144, 162), start=1):
        path = Path(f"runs/regional_v11/e{epoch}/11151300_local.npz")
        with np.load(path) as data:
            station = areas.loc[data["divide"]]
            assert len(station) == len(areas)
            assert np.isclose(station.divide_km2.sum(), data["area"], rtol=1e-12)
            rates = data["local"].astype(np.float64) / 3.6
            time = pd.DatetimeIndex(data["time"])
            truth = data["observed"]
            direct = station.divide_km2.to_numpy() @ rates
            np.testing.assert_allclose(direct, data["direct"], rtol=1e-12, atol=1e-12)
        alternate = station.flowpath_km2.to_numpy() @ rates
        for label, a, b in [
            ("fit", "2009-01-01", "2011-10-01"),
            ("future", "2011-10-01", "2012-10-01"),
        ]:
            inside = (time >= a) & (time < b)
            valid = inside & np.isfinite(truth)
            error = alternate - direct
            sst = ((truth[valid] - truth[valid].mean()) ** 2).sum()
            sq_change = (direct[valid] - truth[valid]) ** 2 - (
                alternate[valid] - truth[valid]
            ) ** 2
            rows.append(
                {
                    "gauge": "11151300",
                    "pass_count": step,
                    "period": label,
                    "hours": inside.sum(),
                    "measured": valid.sum(),
                    "basin_km2": station.divide_km2.sum(),
                    "alt_basin_km2": station.flowpath_km2.sum(),
                    "absolute_change_pct": 100
                    * abs(error[inside]).sum()
                    / direct[inside].sum(),
                    "net_change_pct": 100 * error[inside].sum() / direct[inside].sum(),
                    "largest_change_m3s": abs(error[inside]).max(),
                    "nse_change": sq_change.sum() / sst,
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / "area_effect.csv", index=False, float_format="%.12g")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
