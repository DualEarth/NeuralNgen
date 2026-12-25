"""Extract map geometry in local UTM kilometres plus the divide volume totals.

Run with the NGIAB preparation environment from the NeuralNgen checkout.
The simplified outlines are for printing only. All areas come from the run.
"""

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASINS = {
    "carmel": (32610, ["nex-3326496", "nex-3326501"]),
    "arroyo_seco": (32611, ["nex-3333054"]),
}


def extract(base, run, basin):
    crs, nodes = BASINS[basin]
    path = base / basin / "inputs" / (basin + ".gpkg")

    def layer(name):
        return gpd.read_file(path, layer=name).to_crs(crs)

    divides = layer("divides").set_index("divide_id")
    reaches = layer("flowpaths").set_index("id")
    nexus = layer("nexus")
    record = pd.read_csv(run / ("test-" + basin) / "divides.csv").set_index("divide_id")
    assert set(record.index) == set(divides.index)
    assert set(record.reach_id) == set(reaches.index)
    assert (record.hours == 5856).all()
    assert np.allclose(divides.loc[record.index].areasqkm, record.area_km2)
    origin = divides.total_bounds[:2]

    def xy(coords):
        return np.round((np.array(coords) - origin) / 1000, 3).tolist()

    points = []
    for node in nodes:
        pt = nexus.loc[nexus.id == node].geometry.unique()
        assert len(pt) == 1
        points.append(xy(pt[0].coords)[0])
    elements = []
    for id_, row in record.iterrows():
        polygon = divides.loc[id_].geometry.simplify(15)
        river = reaches.loc[row.reach_id].geometry.simplify(15)
        elements.append(
            {
                "divide": id_,
                "reach": row.reach_id,
                "area": row.area_km2,
                "elevation": row.elev_mean,
                "slope": row.slope_mean,
                "generated_m3": row.local_runoff_m3,
                "polygon": xy(polygon.exterior.coords),
                "lines": [xy(line.coords) for line in getattr(river, "geoms", [river])],
            }
        )
    return {
        "epsg": crs,
        "origin_m": origin.tolist(),
        "nodes": nodes,
        "points": points,
        "elements": elements,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("/data/ngen"))
    parser.add_argument(
        "--run", type=Path, default=ROOT.parent / "runs/carmel_arroyo_seco"
    )
    args = parser.parse_args()
    maps = {b: extract(args.base, args.run, b) for b in BASINS}
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data/networks.json").write_text(
        json.dumps(maps, separators=(",", ":")) + "\n"
    )
