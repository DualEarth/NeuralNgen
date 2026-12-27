"""Read source-basin fitting and validation data, checking original v10 identity."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RUN = REPO / "runs/owp_snow_distributed_v10"
TMP = REPO / "runs/regional_inputs"
CAMELS = Path("/data/CAMELS_US")
MANIFEST = Path("/data/ngen/owp_snow/manifest.json")
FABRIC = Path("/data/ngen/hydrofabric/conus_nextgen.gpkg")
START = pd.Timestamp("2008-12-01")
TRAIN = pd.Timestamp("2009-01-01")
VALIDATION = pd.Timestamp("2011-10-01")
STOP = pd.Timestamp("2012-10-01")
CLOCK = pd.date_range(START, STOP, freq="h", inclusive="left")
PERIODS = {
    "train": (TRAIN, VALIDATION),
    "validation": (VALIDATION, STOP),
}


def sources():
    """Select only the 41 source networks in checkpoint order."""
    metadata = json.loads((RUN / "study.json").read_text())
    plan = json.loads(MANIFEST.read_text())
    assert len(plan["train"]) == len(metadata["basins"]) == 41
    assert not set(plan["train"]).intersection(plan["holdout"])
    assert pd.to_datetime(
        [
            metadata[k]
            for k in ("start_utc", "train_start", "validation_start", "test_start")
        ]
    ).equals(pd.DatetimeIndex([START, TRAIN, VALIDATION, STOP]))
    cases = {}
    for basin in metadata["basins"]:
        station = basin["camels_hourly"]["gauge_id"]
        path = Path(plan["train"][station])
        assert json.loads(path.read_text())["camels_hourly"]["gauge_id"] == station
        assert len(basin["gauges"]) == 1
        cases[station] = (path, basin)
    assert list(cases) == list(plan["train"])
    return cases


def write(records, name):
    pd.DataFrame(records).to_csv(HERE / name, index=False, float_format="%.12g")


def table(name):
    return pd.read_csv(HERE / name, dtype={"gauge": str})


def raw_terrain(cases):
    """Single scans of the original hydrofabric tables."""
    ids = [key for _, b in cases.values() for key in b["network"]["divide_ids"]]
    assert len(ids) == len(set(ids)) == 2348
    where = ",".join("?" for _ in ids)
    with closing(sqlite3.connect(f"file:{FABRIC}?mode=ro", uri=True)) as db:
        data = pd.read_sql_query(
            f'SELECT divide_id,"mean.elevation","mean.slope" FROM "divide-attributes" WHERE divide_id IN ({where})',
            db,
            params=ids,
        ).set_index("divide_id")
        areas = pd.read_sql_query(
            f"SELECT divide_id,areasqkm FROM divides WHERE divide_id IN ({where})",
            db,
            params=ids,
        ).set_index("divide_id")
    assert data.index.is_unique and areas.index.is_unique
    assert len(data) == len(areas) == len(ids)
    return data.join(areas)


def read_archive(path, stamp, keys):
    """An independent pandas reader preserving requested date labels."""
    rows = []
    with pd.read_csv(
        path, usecols=[stamp, *keys], chunksize=65536, float_precision="round_trip"
    ) as reader:
        for f in reader:
            if f[stamp].iloc[0] >= str(STOP):
                break
            labels = pd.to_datetime(f[stamp])
            k = (labels >= START) & (labels < STOP)
            if k.any():
                rows.append(f.loc[k, keys].set_index(labels[k]))
    a = pd.concat(rows)
    assert a.index.is_unique and a.index.is_monotonic_increasing
    return a.reindex(CLOCK)


def audit(station, path, basin, terrain):
    from neuralngen.distributed.data import _gauges, _load_domain
    from neuralngen.distributed.training import _fingerprint

    cfg = json.loads(path.read_text())
    cfg["camels_hourly"]["stop"] = STOP.strftime("%Y-%m-%d")
    domain, camels = _load_domain(cfg, path.parent)
    flow, info = camels.observations()
    assert info == basin["camels_hourly"]
    # The production fingerprint uses only these fields, through validation.
    fit = SimpleNamespace(
        domain=domain,
        observed=flow,
        gauges=_gauges(domain.network, {cfg["outlet"]}, cfg["outlet"]),
        train=slice(CLOCK.get_loc(TRAIN), CLOCK.get_loc(VALIDATION)),
        validation=slice(CLOCK.get_loc(VALIDATION), len(CLOCK)),
    )
    assert _fingerprint(fit) == basin["case_signature"]
    assert (domain.times == CLOCK).all()
    assert len(fit.gauges) == 1
    assert fit.gauges[0].location_id == basin["gauges"][0]["location_id"]
    assert domain.forcing.shape == (len(domain.network), len(CLOCK), 2)
    assert len(domain.network) == 1 or domain.forcing.stride(0) == 0
    # The raw hydrofabric uses elevation in cm and terrain slope angles
    # based on a vertical cm per horizontal m ratio.
    raw = terrain.loc[list(domain.network.divide_ids)]
    attrs = np.column_stack(
        (raw["mean.elevation"] / 100, np.tan(np.deg2rad(raw["mean.slope"])) * 10)
    )
    np.testing.assert_allclose(attrs, domain.attributes.numpy(), rtol=1e-11, atol=1e-11)
    area = raw.areasqkm.to_numpy()
    np.testing.assert_allclose(area, domain.network.area_km2, rtol=1e-10)
    area_km2 = fit.gauges[0].area_km2
    np.testing.assert_allclose(area.sum(), area_km2)
    header_area = int(Path(info["area_file"]).read_text().splitlines()[2])
    assert header_area == info["normalization_area_m2"]
    weather = read_archive(
        info["forcing_file"],
        "time",
        ["APCP_surface", "TMP_2maboveground", "DSWRF_surface"],
    )
    p, t, sw = weather.to_numpy().T
    assert np.isfinite(p).all() and np.isfinite(t).all()
    assert p.min() >= 0 and t.min() > 175 and t.max() < 350
    wx_error = np.abs(weather.to_numpy()[:, :2] - domain.forcing[0].numpy())
    np.testing.assert_allclose(wx_error, 0, atol=1e-10)
    observations = read_archive(
        info["observation_file"], "date", ["QObs(mm/h)", "QObs count", "utcoffset(h)"]
    )
    q, counts, offset = observations.to_numpy().T
    q = np.where(q < 0, np.nan, q)
    m3s = q * header_area / 3_600_000
    obs_error = np.abs(m3s - flow[0].numpy())
    np.testing.assert_allclose(
        m3s, flow[0].numpy(), rtol=1e-10, atol=1e-10, equal_nan=True
    )
    depth = m3s * 3.6 / area_km2
    assert np.isfinite(depth[fit.train]).sum() == basin["training_observations"][0]
    assert (
        np.isfinite(depth[fit.validation]).sum() == basin["validation_observations"][0]
    )
    np.testing.assert_allclose(
        (np.nanstd(depth[fit.train]) + 0.1) * area_km2 / 3.6,
        basin["gauge_scales_m3s"][0],
    )
    np.savez(
        TMP / f"{station}.npz",
        p=p,
        t=t,
        sw=sw,
        obs=m3s,
        depth=depth,
        count=counts,
        offset=offset,
    )
    elev, slope = np.average(attrs, weights=area, axis=0)
    return {
        "gauge": station,
        "location": fit.gauges[0].location_id,
        "signature": basin["case_signature"],
        "divides": len(area),
        "area_km2": area_km2,
        "header_km2": header_area * 1e-6,
        "elev_m": elev,
        "slope_m_km": slope,
        "elev_range_m": np.ptp(attrs[:, 0]),
        "slope_range_m_km": np.ptp(attrs[:, 1]),
        "weather_max_error": wx_error.max(),
        "obs_max_error_m3s": np.nanmax(obs_error),
        "attr_max_error": np.abs(attrs - domain.attributes.numpy()).max(),
        "area_max_error_km2": np.abs(area - domain.network.area_km2).max(),
        "p_min": p.min(),
        "p_max": p.max(),
        "temp_k_min": t.min(),
        "temp_k_max": t.max(),
        "train_valid": basin["training_observations"][0],
        "val_valid": basin["validation_observations"][0],
    }


def series(gauge):
    with np.load(TMP / f"{gauge}.npz") as data:
        return pd.DataFrame(dict(data), index=CLOCK)


def main():
    import torch

    torch.set_num_threads(1)
    TMP.mkdir(exist_ok=True, parents=True)
    cases = sources()
    terrain = raw_terrain(cases)
    rows = []
    for g, (path, b) in cases.items():
        print("Checking", g, flush=True)
        rows.append(audit(g, path, b, terrain))
    a = pd.DataFrame(rows)
    owp = (
        pd.read_csv(
            CAMELS / "camels_attributes_v2.0/camels_owp.txt",
            sep=";",
            dtype={"gauge_id": str},
        )
        .set_index("gauge_id")
        .loc[a.gauge]
    )
    topo = (
        pd.read_csv(
            CAMELS / "camels_attributes_v2.0/camels_topo.txt",
            sep=";",
            dtype={"gauge_id": str},
        )
        .set_index("gauge_id")
        .loc[a.gauge]
    )
    np.testing.assert_allclose(owp.area_sqkm, a.area_km2, rtol=1e-6, atol=1e-6)
    a["basin_owp_elev_m"] = owp.ele_mt_mean.to_numpy()
    a["basin_owp_slope_m_km"] = np.tan(np.deg2rad(owp.slp_dg_mean.to_numpy())) * 1000
    a["camels_elev_m"] = topo.elev_mean.to_numpy()
    a["camels_slope_m_km"] = topo.slope_mean.to_numpy()
    a["gauge_lon"] = topo.gauge_lon.to_numpy()
    a["gauge_lat"] = topo.gauge_lat.to_numpy()
    write(a, "sources.csv")


if __name__ == "__main__":
    main()
