"""Prepare USGS 11098000 near Pasadena on the same hourly grid as Carmel."""

import argparse
from pathlib import Path

import carmel_observations
from prepare_carmel import ARROYO_SECO, START, STOP, prepare

DATA = Path("/data/ngen")


def prepare_pasadena(root):
    if (root / "inputs").exists():
        raise FileExistsError(root / "inputs")
    carmel_observations.prepare(
        root, START.date(), STOP.date(), gauges={"11098000": ARROYO_SECO.outlet}
    )
    return prepare(DATA / "hydrofabric/conus_nextgen.gpkg", root, basin=ARROYO_SECO)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, nargs="?", default=DATA / ARROYO_SECO.name
    )
    print(prepare_pasadena(parser.parse_args().directory))
