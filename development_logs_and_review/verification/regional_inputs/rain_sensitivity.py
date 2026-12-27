"""Counterfactual precipitation only, frozen v10 direct runoff, source sites."""

import time

import numpy as np
import pandas as pd
import torch
from decompose import PASSES, REPLAY, measure
from source_data import CLOCK, RUN, TMP, VALIDATION, series, table, write

from neuralngen.distributed.owp import OWPLSTM
from neuralngen.distributed.training import _chunks

BOUNDARY = CLOCK.get_loc(VALIDATION)
END = len(CLOCK) - 1


def input_choices(gauge, df):
    raw = df.p.to_numpy()
    choices = {
        "original": raw[BOUNDARY:END],
        "next_label": raw[BOUNDARY + 1 : END + 1],
        "previous_label": raw[BOUNDARY - 1 : END - 1],
    }
    with np.load(TMP / f"{gauge}_references.npz") as data:
        choices["other_aorc"] = data["other"][BOUNDARY:END]
        if np.isfinite(data["nldas"][BOUNDARY:END]).all():
            choices["nldas"] = data["nldas"][BOUNDARY:END]
    assert all(np.isfinite(r).all() and r.min() >= 0 for r in choices.values())
    return choices


def runoff(model, weather, attributes, state, weights):
    flow = []
    for cut in _chunks(0, len(weather)):
        x = weather[cut].expand(len(attributes), -1, -1)
        y, state = model(x, attributes, state)
        flow.append(weights @ y.double())
    return torch.cat(flow).numpy()


@torch.no_grad()
def check(station, epoch, model, digest, inputs=input_choices):
    gauge = station.gauge
    df = series(gauge)
    with np.load(REPLAY / f"e{epoch}/{gauge}_local.npz") as src:
        assert digest == src["digest"].item()
        assert src["signature"].item() == station.signature
        assert (CLOCK == src["time"]).all()
        assert src["gauge"].item() == gauge
        x = torch.from_numpy(src["weather"])
        attrs = torch.from_numpy(src["attributes"])
        w = torch.from_numpy(src["weights"])
        reference = src["direct"][BOUNDARY:END] * 3.6 / src["area"].item()
    y = df.depth.to_numpy()[BOUNDARY:END]
    choices = inputs(gauge, df)
    assert x.shape == (len(df), 2) and attrs.shape == (len(w), 2)
    np.testing.assert_allclose(w.sum().item(), 1)
    state = None
    for cut in _chunks(0, BOUNDARY):
        _, state = model(x[cut].expand(len(attrs), -1, -1), attrs, state)
    out = []
    for name, values in choices.items():
        if values.ndim == 1:
            data = x[BOUNDARY:END].clone()
            data[:, 0] = torch.from_numpy(values)
        else:
            data = torch.from_numpy(values)
        assert data.shape == (END - BOUNDARY, 2)

        prediction = runoff(model, data, attrs, state, w)
        if name == "original":
            np.testing.assert_allclose(prediction, reference, rtol=1e-8, atol=5e-10)
        stats = measure(y, prediction)
        out.append(
            {
                "gauge": gauge,
                "pass_count": PASSES[epoch],
                "rain": name,
                "precip_mm": data[:, 0].numpy().sum(),
                "valid": stats["valid"],
                "nse": stats["nse"],
                "volume_bias_pct": stats["bias_pct"],
                "r": stats["r"],
                "sim_mean_mm_h": stats["q_sim_mean"],
                "rmse_mm_h": stats["rmse"],
                "mean_abs_change_mm_h": np.mean(abs(prediction - reference)),
                "max_abs_change_mm_h": np.max(abs(prediction - reference)),
                "cumulative_pred_mm": prediction.sum(),
            }
        )
    return out


def summarize(data):
    baseline = data[data.rain == "original"].set_index(["pass_count", "gauge"])
    rows = []
    for (count, label), group in data.groupby(["pass_count", "rain"]):
        ref = baseline.loc[count].loc[group.gauge]
        q = group.set_index("gauge")
        delta = q.nse - ref.nse
        ok = (q.nse >= 0.5) & (q.volume_bias_pct.abs() <= 25)
        rows.append(
            {
                "pass_count": count,
                "rain": label,
                "stations": len(q),
                "med_base_nse": ref.nse.median(),
                "med_nse": q.nse.median(),
                "med_paired_d_nse": delta.median(),
                "nse_improved": delta.gt(1e-10).sum(),
                "med_base_abs_bias": ref.volume_bias_pct.abs().median(),
                "med_abs_bias": q.volume_bias_pct.abs().median(),
                "passed": ok.sum(),
                "med_r": q.r.median(),
                "med_paired_altered_volume_pct": 100
                * (q.cumulative_pred_mm / ref.cumulative_pred_mm - 1).abs().median(),
            }
        )
    return rows


def main():
    torch.set_num_threads(1)
    start = time.monotonic()
    rows = []
    sources = table("sources.csv")
    for epoch in (3, 2, 1):
        model = (
            OWPLSTM.from_owp(RUN / f"epoch-{epoch:03d}/config.yml")
            .cpu()
            .eval()
            .requires_grad_(False)
        )
        digest = model.digest().hex()
        for station in sources.itertuples():
            rows.extend(check(station, epoch, model, digest))
            print(
                f"{time.monotonic() - start:.1f} s  e{epoch}  {station.gauge}",
                flush=True,
            )
        current = pd.DataFrame(rows)
        current.to_csv(TMP / "rain_progress.csv", index=False)
        print(
            pd.DataFrame(summarize(current)).round(5).to_string(index=False), flush=True
        )
    write(current, "rain_sensitivity.csv")
    write(summarize(current), "rain_summary.csv")


if __name__ == "__main__":
    main()
