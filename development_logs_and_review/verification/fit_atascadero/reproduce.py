"""CPU checks on saved Atascadero fitting replays. Run from NeuralNgen with PYTHONPATH=src."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neuralngen.distributed.owp import OWPLSTM
from neuralngen.distributed.routing import SaintVenant

OUT = Path(__file__).resolve().parent
RUNS = OUT.parents[2] / "runs/fit_dynamics"
GAUGE = "11120000"
CASES = [("v9", i) for i in range(4)] + [
    (k, 0) for k in ("shuffled72", "physical", "delay")
]
# The saved panel concatenates 75 Carmel, 6 Arroyo Seco and 9 Corralitos rows first.
FIRST = 75 + 6 + 9
WARM = 720
HOURS = 52 * 168


def save(records, name):
    pd.DataFrame(records).to_csv(
        OUT / (name + ".csv"), index=False, float_format="%.10g"
    )


def folder(tag):
    return RUNS / "routed" / f"coast-1-0-101-{tag}"


def nse(y, q):
    mask = np.isfinite(y)
    return 1 - np.sum((q[mask] - y[mask]) ** 2) / np.sum(
        (y[mask] - y[mask].mean()) ** 2
    )


def shifts(y, q):
    # Positive lags delay the simulation. Hold observed hours fixed across shifts.
    scores = np.array(
        [nse(y[24:-24], q[24 - i : len(q) - 24 - i]) for i in range(-24, 25)]
    )
    return scores[24], scores.argmax() - 24, scores.max()


class Atascadero:
    def __init__(self):
        self.study = s = torch.load(
            RUNS / (GAUGE + ".pt"), weights_only=False, map_location="cpu"
        )
        first = s.domain.times.get_loc(pd.Timestamp("2018-10-01"))
        training = slice(first, first + HOURS)
        assert first >= max(s.train.start, WARM) and training.stop <= s.train.stop
        self.dates = s.domain.times[training]
        self.met = s.domain.forcing[:, first - WARM : training.stop]
        self.areas = torch.tensor(s.domain.network.area_km2, dtype=torch.double)
        self.area = s.gauges[0].area_km2
        self.w = (self.areas / self.area).numpy()
        assert len(self.w) == 11 and abs(self.w.sum() - 1) < 1e-10
        self.y = (s.observed[0, training] * 3.6 / self.area).numpy()
        self.x = self.met[:, WARM:].numpy()
        self.rain = self.w @ self.x[:, :, 0]
        self.peak = int(np.nanargmax(self.y))
        self.day = int(self.rain.argmax() // 24 * 24)
        self.storm = slice(self.day, self.day + 24)
        assert self.dates[self.day] == pd.Timestamp("2019-02-02")
        assert self.peak == self.day + 18 and self.rain.argmax() == self.day + 16
        assert np.isfinite(self.y).sum() == 8732
        self.channel = SaintVenant(s.domain.network)

    def saved(self, tag, epoch):
        path = folder(tag)
        df = pd.read_csv(path / "scores.csv", dtype={"gauge": str})
        scores = df[df.epoch == epoch].reset_index(drop=True)
        j = scores.gauge.tolist().index(GAUGE)
        with np.load(path / f"replay_{epoch:03}.npz") as archive:
            np.testing.assert_allclose(self.y, archive["y"][j], equal_nan=True)
            z = archive["local"][FIRST : FIRST + len(self.w)]
            a = archive["a"][j]
            q = archive["q"][j]
        np.testing.assert_allclose(self.w @ z, a, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(nse(self.y, q), scores.nse[j])
        np.testing.assert_allclose(nse(self.y, a), scores.local_nse[j])
        state = torch.load(
            path / f"check_{epoch:03}.pt", map_location="cpu", weights_only=True
        )
        model = OWPLSTM(
            **{
                k: state[k]
                for k in ("input_mean", "input_std", "output_mean", "output_std")
            }
        )
        model.load_state_dict(state)
        model.eval()
        assert model.digest().hex() == scores.model[j]
        return z, a, q, model

    def summarize(self, tag, epoch):
        z, a, q, model = self.saved(tag, epoch)
        y = self.y
        finite = np.isfinite(y)
        pair = slice(self.peak - 1, self.peak + 1)
        without_pair = finite.copy()
        without_pair[pair] = False
        without_day = finite.copy()
        without_day[self.storm] = False
        var = (y - np.nanmean(y)) ** 2
        residual = (q - y) ** 2
        base, lag, shift = shifts(y, q)
        head = model.network.head
        norm = float(head.weight.abs().double().sum())
        bias = head.bias.item()
        sd = model.output_std.item()
        mu = model.output_mean.item()
        limit = max(0, mu + sd * (bias + norm))
        assert z.max() <= limit + 1.0e-6 and a.max() <= limit + 1.0e-6
        # Even an oracle hitting every observed value below the cap cannot exceed this direct score.
        upper = nse(y, np.minimum(y, limit))
        assert upper >= nse(y, a) - 1.0e-6
        stats = {
            "tag": tag,
            "epoch": epoch,
            "paired_hours": finite.sum(),
            "routed_nse": nse(y, q),
            "bias_pct": 100 * np.nansum(q - y) / np.nansum(y),
            "local_nse": nse(y, a),
            "trimmed_routed_nse": base,
            "best_shift_h": lag,
            "best_shift_nse": shift,
            "nse_without_two_hours": nse(y[without_pair], q[without_pair]),
            "nse_without_day": nse(y[without_day], q[without_day]),
            "two_hours_variance_pct": 100 * var[pair].sum() / np.nansum(var),
            "two_hours_sse_pct": 100 * residual[pair].sum() / np.nansum(residual),
            "day_sse_pct": 100 * residual[self.storm].sum() / np.nansum(residual),
            "observed_day_mm": y[self.storm].sum(),
            "rain_day_mm": self.rain[self.storm].sum(),
            "local_day_mm": a[self.storm].sum(),
            "routed_day_mm": q[self.storm].sum(),
            "observed_peak_mm_h": y[self.peak],
            "local_max_day_mm_h": a[self.storm].max(),
            "routed_max_day_mm_h": q[self.storm].max(),
            "simulated_at_peak_mm_h": q[self.peak],
            "peak_day_hour_local_utc": a[self.storm].argmax(),
            "peak_day_hour_routed_utc": q[self.storm].argmax(),
            "head_l1": norm,
            "head_bias": bias,
            "output_mean": mu,
            "output_std": sd,
            "cap_mm_h": limit,
            "hours_over_cap": np.sum(y > limit),
            "direct_nse_upper": upper,
        }
        tests = []
        if epoch in (0, 3):
            src = self.met
            attrs = self.study.domain.attributes
            state = None
            end = WARM + self.day
            for i in range(0, end, 168):
                _, state = model(src[:, i : min(i + 168, end)], attrs, state)
            hidden = []
            hook = head.register_forward_pre_hook(
                lambda _, inputs: hidden.append(inputs[0])
            )
            w = head.weight[0].double().numpy()
            importance = self.w[:, None] * np.abs(w)[None, :] / norm
            digest = model.digest()
            for factor in (0.0, 0.5, 1.0, 2.0):
                met = src[:, end : end + 24].clone()
                met[:, :, 0] *= factor
                p, _ = model(met, attrs, state)
                predicted = p.double().numpy()
                avg = self.w @ predicted
                t = avg.argmax()
                alignment = hidden.pop()[:, t].double().numpy() * np.sign(w)[None, :]
                if factor == 1:
                    np.testing.assert_allclose(
                        predicted, z[:, self.storm], rtol=1.0e-5, atol=1.0e-6
                    )
                tests.append(
                    {
                        "tag": tag,
                        "epoch": epoch,
                        "rain_multiplier": factor,
                        "rain_mm": factor * self.rain[self.storm].sum(),
                        "local_peak_mm_h": avg[t],
                        "peak_hour": t,
                        "local_observed_peak_mm_h": avg[self.peak - self.day],
                        "local_day_mm": avg.sum(),
                        "cap_mm_h": limit,
                        "peak_pct_cap": 100 * avg[t] / limit,
                        "share_saturated_pct": 100
                        * np.sum(importance * (alignment > 0.9)),
                    }
                )
            hook.remove()
            assert digest == model.digest()
        return stats, tests

    def route(self, z, state=None):
        rates = torch.as_tensor(z, dtype=torch.double) * self.areas[:, None] / 3.6
        result = self.channel(rates, state)
        p = (self.study.gauge_discharge(result.discharge)[0] * 3.6 / self.area).numpy()
        error = float(result.residual.abs().max())
        assert error < 1.0e-6
        return p, result.state, error, result.steps

    def pulses(self):
        rows = []
        curves = {}
        for hours, amounts in [
            (1, (0.1, 1.0, 2.0, 5.0, 10.0, 20.0)),
            (2, (10.0, 20.0)),
        ]:
            for amount in amounts:
                name = f"{hours}h_{amount:g}mm"
                z = np.zeros((len(self.w), 24))
                z[:, :hours] = amount / hours
                p, _, error, steps = self.route(z)
                curves[name] = p
                rows.append(
                    {
                        "name": name,
                        "duration_h": hours,
                        "input_mm": amount,
                        "input_peak_mm_h": amount / hours,
                        "output_peak_mm_h": p.max(),
                        "peak_hour": p.argmax(),
                        "peak_fraction": p.max() * hours / amount,
                        "centroid_h": np.average(np.arange(len(p)), weights=p),
                        "volume_out_24h_pct": 100 * p.sum() / amount,
                        "max_abs_err_m3": error,
                        "solver_steps": steps,
                        "above_half_peak_hours": np.sum(p >= p.max() / 2),
                    }
                )
        save(rows, "pulses")
        save(dict(hour=np.arange(24), **curves), "pulse_response")

    def storm_reroute(self):
        z, _, q, _ = self.saved("delay", 0)
        period = slice(self.day, self.day + 72)
        _, initial, _, _ = self.route(z[:, self.day - 120 : self.day])
        frozen = [member.clone() for member in initial]
        wet = np.convolve(self.rain[self.storm], np.ones(2), "valid").argmax()
        assert wet == 15
        whole = z[:, period].copy()
        compressed = whole.copy()
        compressed[:, :24] = 0
        compressed[:, wet : wet + 2] = whole[:, :24].sum(1, keepdims=True) / 2
        np.testing.assert_allclose(
            compressed[:, :24].sum(1), whole[:, :24].sum(1), rtol=1e-12
        )
        half = whole.copy()
        half[:, :24] = self.x[:, self.storm, 0] * 0.5
        rows = []
        trace = {
            "time_utc": self.dates[period],
            "observed": self.y[period],
            "rain": self.rain[period],
            "rain_min": self.x[:, period, 0].min(0),
            "rain_max": self.x[:, period, 0].max(0),
            "temperature_K": self.w @ self.x[:, period, 1],
        }
        for key, local in [
            ("delay_replay", whole),
            ("same_daily_depth_two_hour", compressed),
            ("half_of_rain", half),
        ]:
            p, _, error, steps = self.route(local, initial)
            for inp, original in zip(initial, frozen):
                torch.testing.assert_close(inp, original, rtol=0, atol=0)
            a = self.w @ local
            trace[key + "_local"] = a
            trace[key + "_routed"] = p
            if key == "delay_replay":
                agreement = np.max(np.abs(p - q[period]))
                print("CPU replay max discrepancy (mm/h)", agreement)
                assert agreement < 1.0e-6
            rows.append(
                {
                    "scenario": key,
                    "local_day_mm": a[:24].sum(),
                    "local_peak_mm_h": a[:24].max(),
                    "routed_day_mm": p[:24].sum(),
                    "routed_peak_mm_h": p[:24].max(),
                    "peak_utc_hour": p[:24].argmax(),
                    "routed_at_observed_peak_mm_h": p[self.peak - self.day],
                    "peak_half_width_h": (p[:24] >= p[:24].max() / 2).sum(),
                    "max_abs_balance_m3": error,
                    "substeps": steps,
                }
            )
        for tag, e in CASES:
            if tag != "delay":
                _, _, p, _ = self.saved(tag, e)
                trace[f"{tag}_{e}"] = p[period]
        save(rows, "storm_cases")
        save(pd.DataFrame(trace).iloc[:36], "storm_trace")


@torch.no_grad()
def main():
    start = time.monotonic()
    torch.set_num_threads(1)
    site = Atascadero()
    summaries = []
    rain = []
    for tag, e in CASES:
        row, interventions = site.summarize(tag, e)
        summaries.append(row)
        rain.extend(interventions)
    save(summaries, "replay")
    save(rain, "rain_response")
    site.pulses()
    site.storm_reroute()
    print("Elapsed CPU check (s)", time.monotonic() - start)


if __name__ == "__main__":
    main()
