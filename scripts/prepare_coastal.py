"""Prepare independent coastal California cases using one shared NOAA cache.

The supplemental registry selects two spatially matched reserves. After
both are prepared, run check_coastal_geometry.py --supplemental to validate
independence from each other and all original regional sites.
"""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

import carmel_observations
import pandas as pd
from check_coastal_geometry import inventory, preflight
from prepare_carmel import START, STOP, Basin, prepare


def build(data, gauge, *, observations_only=False):
    """Check the USGS crosswalk, site area and label coverage before fetching weather."""
    record = inventory().loc[gauge]
    basin = Basin(
        gauge, record["outlet"], int(record["divides"]), float(record["area_km2"])
    )
    root = data / "coastal" / gauge
    source = data / "hydrofabric/conus_nextgen.gpkg"
    if record.supplemental:
        preflight(source, record)
    else:
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as db:
            sections = db.execute(
                "SELECT id, nex_id FROM hydrolocations WHERE hl_reference='gages' AND hl_link=?",
                (gauge,),
            ).fetchall()
        if not any(basin.outlet in row for row in sections):
            raise ValueError(f"Gauge crosswalk mismatch for {gauge}")
    if abs(basin.area_km2 / (float(record["reported_mi2"]) * 1.609344**2) - 1) > 0.05:
        raise ValueError(f"Check station area for {gauge}")
    case = root / "inputs/case.json"
    if case.is_file():
        raise FileExistsError(case)
    carmel_observations.prepare(
        root, START.date(), STOP.date(), gauges={gauge: basin.outlet}
    )
    obs = pd.read_csv(root / "observations.csv")
    blocks = [obs.iloc[720:35784], obs.iloc[35784:44544], obs.iloc[44544:]]
    coverage = [block.discharge_m3s.notna().mean() for block in blocks]
    print(gauge, "hourly coverage", coverage, flush=True)
    if min(coverage) < 0.80 or any(
        block.discharge_m3s.nunique() < 2 for block in blocks
    ):
        raise ValueError(f"Insufficient discharge record for {gauge}")
    if observations_only:
        return root / "observations.csv"
    return prepare(source, root, basin=basin, weather_cache=data / "coastal/aorc")


if __name__ == "__main__":
    stations = inventory().index.tolist()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gauge", choices=stations)
    parser.add_argument("--data", type=Path, default=Path("/data/ngen"))
    parser.add_argument("--observations-only", action="store_true")
    args = parser.parse_args()
    print(
        build(
            args.data.resolve(),
            args.gauge,
            observations_only=args.observations_only,
        )
    )
