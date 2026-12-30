"""Replay the supplied hourly examples in the NOAA-OWP LSTM Basic Model Interface."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lstm.bmi_lstm import bmi_LSTM

RAIN = "atmosphere_water__liquid_equivalent_precipitation_rate"
TEMPERATURE = "land_surface_air__temperature"
DEPTH = "land_surface_water__runoff_depth"
FLOW = "land_surface_water__runoff_volume_flux"


def check(site, config, rows):
    expected = rows[["local_runoff_mm_h", "lateral_m3_s"]].to_numpy()
    simulated = np.empty_like(expected)
    model = bmi_LSTM()
    model.initialize(config)
    try:
        if model.get_time_step() != 3600 or model.get_current_time() != 0:
            raise ValueError("Expected an hourly model initialized at time zero")
        for i, sample in enumerate(rows.itertuples(index=False)):
            model.set_value(RAIN, np.array([sample.APCP_surface]))
            model.set_value(TEMPERATURE, np.array([sample.TMP_2maboveground]))
            model.update()
            simulated[i, 0] = 1000 * model.get_value_ptr(DEPTH)[0]
            simulated[i, 1] = model.get_value_ptr(FLOW)[0]
        if model.get_current_time() != 3600 * len(rows):
            raise ValueError("Unexpected final BMI time")
    finally:
        model.finalize()
    if not np.isfinite(simulated).all() or (simulated < 0).any():
        raise ValueError("Expected finite, nonnegative runoff and lateral flow")
    np.testing.assert_allclose(simulated, expected, rtol=0, atol=1e-5, equal_nan=False)
    depth_error, flow_error = np.abs(simulated - expected).max(axis=0)
    print(
        f"{site} passed {len(rows)} hours. Maximum absolute differences "
        f"were {depth_error:.3g} mm and {flow_error:.3g} m³/s."
    )


if __name__ == "__main__":
    # The official BMI resolves relative YAML paths from the working directory.
    os.chdir(Path(__file__).resolve().parent)
    torch.set_num_threads(1)
    data = pd.read_csv("transfer_check.csv", float_precision="round_trip")
    for site, config in (("low", "example_bmi.yml"), ("high", "example_bmi_high.yml")):
        rows = data.loc[data.site == site]
        np.testing.assert_array_equal(rows.hour.to_numpy(), np.arange(336))
        check(site, config, rows)
    hoh = pd.read_csv(
        "hoh_hourly.csv.gz", parse_dates=["time_utc"], float_precision="round_trip"
    )
    expected = pd.date_range("2018-09-01", periods=50400, freq="h")
    if not pd.DatetimeIndex(hoh.time_utc).equals(expected):
        raise ValueError("Unexpected Hoh River timestamps")
    check("cat-3050097", "example_hoh.yml", hoh)
