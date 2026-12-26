"""Check how well a shared OWP LSTM can fit two six-gauge training panels.

Keep the calendar of each archive. The weather and labels in the fitted
interval come exclusively from the original training period. The fixed
panels exclude spatial test gauges. This experiment measures fitting ability.
"""

import argparse
import json
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from response_fit import PASSES, REFINEMENT, TAPS, estimate_filters, refine, warm_start

from neuralngen.distributed import training as tr
from neuralngen.distributed.data import load_study, new_regional_model
from neuralngen.distributed.diagnostics import FittingReplay
from neuralngen.distributed.optimization import upstream_weights

MIXED = ("11451100", "11468500", "11176400", "01137500", "01170100", "09492400")
COAST = {
    "carmel": ("11143200", "11143250"),
    "arroyo_seco": ("11098000",),
    "coastal/11159200": ("11159200",),
    "coastal/11120000": ("11120000",),
    "coastal/11111500": ("11111500",),
}
COAST_PLAN = Path(__file__).resolve().parents[1] / "configs/coastal/plan.json"
SPIN = 30 * 24
HOURS = 52 * 168


def _shorten(study, start):
    first = study.domain.times.get_loc(start)
    lo = first - SPIN
    # The regional study reader checks for some variable validation flow.
    # Reserve 47 unused hours for that check and a final masked placeholder.
    end = first + HOURS + 48
    if lo < 0 or first < study.train.start or end > study.train.stop:
        raise ValueError("The entire scored and reserve interval must be training data")
    domain = replace(
        study.domain,
        times=study.domain.times[lo:end],
        forcing=study.domain.forcing[:, lo:end],
    )
    labels = study.observed[:, lo:end].clone()
    labels[:, :SPIN] = torch.nan
    labels[:, -1] = torch.nan
    stop = SPIN + HOURS
    return replace(
        study,
        domain=domain,
        observed=labels,
        train=slice(SPIN, stop),
        validation=slice(stop, stop + 47),
        test=slice(stop + 47, stop + 48),
    )


def panel(root, name):
    plan = json.loads((root / "owp_snow/manifest.json").read_text())
    train, holdout = plan["train"], plan["holdout"]
    expected = set(MIXED) | {g for group in COAST.values() for g in group}
    coastal_plan = json.loads(COAST_PLAN.read_text())
    excluded = set(holdout) | set(coastal_plan["holdouts"])
    if train.keys() & holdout.keys() or expected & excluded:
        raise ValueError("Training and spatial holdout gauges overlap")
    studies, ids = [], []
    if name == "mixed":
        if not set(MIXED) <= train.keys():
            raise ValueError("Mixed panel must come from the OWP training pool")
        for gauge in MIXED:
            s = load_study(train[gauge])
            if (s.camels_source or {}).get("gauge_id") != gauge or len(s.gauges) != 1:
                raise ValueError(f"Unexpected training gauge for {gauge}")
            studies.append(_shorten(s, pd.Timestamp("2009-10-01")))
            ids.append(gauge)
    elif name == "coast":
        sources = set(coastal_plan["initial"]) | set(coastal_plan["additional"])
        for directory, gauges in COAST.items():
            if Path(directory).name not in sources:
                raise ValueError(f"{directory} is outside the coastal training pool")
            path = root / directory
            data = json.loads((path / "observations.json").read_text())["gauges"]
            s = load_study(path / "inputs/case.json")
            locations = {item["location_id"]: g for g, item in data.items()}
            if (
                set(data) != set(gauges)
                or len(locations) != len(gauges)
                or set(locations) != {g.location_id for g in s.gauges}
            ):
                raise ValueError(f"Coastal gauge mapping changed at {path}")
            studies.append(_shorten(s, pd.Timestamp("2018-10-01")))
            ids.extend(locations[g.location_id] for g in s.gauges)
    else:
        raise ValueError(f"Unknown panel {name}")
    return studies, ids


@torch.no_grad()
def replay(region, ids, output):
    """Run both projections on the same divide outputs under fixed weights."""
    studies = region.studies
    period = region.first.train
    frozen = deepcopy(region.local).cpu().eval()
    systems = tuple(
        tr.DistributedLSTM(frozen, s.domain, channel=system.channel).eval()
        for s, system in zip(studies, region.systems)
    )
    gauges = [FittingReplay(s) for s in studies]
    local = [[] for _ in studies]
    for group in tr._groups(systems):
        batch = systems[group]
        domains = [s.domain for s in studies[group]]
        states = tr._spin_up(batch, domains, period.start)
        for cut in tr._chunks(period.start, period.stop):
            for j, result in enumerate(tr._advance(batch, domains, states, cut)):
                states[j] = result.state
                i = group.start + j
                gauges[i].record(cut, result)
                local[i].append(result.local_mm_h.double())
    depth = torch.cat([torch.cat(chunks, dim=1) for chunks in local])
    areas = torch.cat([s._gauge_areas() for s in studies])[:, None]
    actual = torch.cat([s.observed_depth()[:, period] for s in studies])
    routed = torch.cat([g.pred for g in gauges]) * 3.6 / areas
    direct = upstream_weights(studies) @ depth
    scores = pd.concat([g.metrics() for g in gauges], ignore_index=True)
    # Reuse the gauge scorer with the same paired mask for runoff before
    # transport. Keep separate column names to avoid reporting proxy skill.
    before = []
    for s, values in zip(
        studies, (direct * areas / 3.6).split([len(s.gauges) for s in studies])
    ):
        projected = FittingReplay(s)
        projected.pred.copy_(values)
        before.append(projected.metrics())
    local_scores = pd.concat(before, ignore_index=True)
    scores.insert(0, "gauge", ids)
    scores["direct_nse"] = local_scores.nse
    scores["direct_volume_bias_pct"] = local_scores.volume_bias_pct
    scores["passed"] = (scores.nse >= 0.5) & (scores.volume_bias_pct.abs() <= 25)
    scores["model"] = frozen.digest().hex()
    if not torch.isfinite(depth).all() or (depth < 0).any():
        raise FloatingPointError("Invalid physical divide runoff")
    totals = []
    for s, q in zip(studies, depth.split([len(s.domain.network) for s in studies])):
        stats = tr._divide_totals(s, period, q.sum(1))
        stats["zero_fraction"] = (q == 0).double().mean(1).numpy()
        totals.append(stats)
    pd.concat(totals, ignore_index=True).to_csv(
        output.with_name(f"{output.stem}_divides.csv"), index=False
    )
    np.savez(
        output,
        gauge=np.asarray(ids),
        divide=np.asarray(
            [key for s in studies for key in s.domain.network.divide_ids]
        ),
        time=region.first.domain.times[period].to_numpy().astype("datetime64[ns]"),
        y=actual.numpy(),
        q=routed.numpy(),
        a=direct.numpy(),
        local=depth.numpy(),
    )
    return scores


def _check_separation(panels):
    used = set()
    for studies, ids in panels.values():
        if len(set(ids)) != len(ids) or len(ids) != sum(len(s.gauges) for s in studies):
            raise ValueError("Expected one distinct USGS identifier per gauge")
        current = set(ids)
        for s in studies:
            net = s.domain.network
            current.update(net.divide_ids)
            current.update(net.reach_ids)
            current.update(net.nexus_ids)
            current.update(g.location_id for g in s.gauges)
        if current & used:
            raise ValueError(f"Training panels overlap at {min(current & used)}")
        used.update(current)


def _score(model, panels, regions, destination):
    destination.mkdir()
    torch.save(
        {k: v.cpu() for k, v in model.state_dict().items()}, destination / "model.pt"
    )
    frames = []
    for name, region in regions.items():
        region.local.load_state_dict(model.state_dict())
        t = time.monotonic()
        frame = replay(region, panels[name][1], destination / f"{name}.npz")
        frame["panel"] = name
        frame["replay_seconds"] = time.monotonic() - t
        if frame.model.iloc[0] != model.digest().hex():
            raise RuntimeError("Replay used a different model")
        frames.append(frame)
        print(
            f"{name} training NSE {frame.nse.median():.3f} (median), "
            f"{frame.passed.sum()}/{len(frame)} meet both thresholds",
            flush=True,
        )
    scores = pd.concat(frames, ignore_index=True)
    scores.to_csv(destination / "scores.csv", index=False)
    return scores


def _fit_filters(panels, output):
    rows = []
    for name, (_, ids) in panels.items():
        with np.load(output / "runoff" / f"{name}.npz", allow_pickle=False) as sim:
            if sim["gauge"].tolist() != ids:
                raise ValueError(f"Unexpected gauge order in {name}")
            coefficients = estimate_filters(sim["a"], sim["q"])
        rows.append(pd.DataFrame(coefficients, index=ids))
    taps = pd.concat(rows)
    taps.to_csv(output / "travel_time.csv", index_label="gauge")
    return taps.to_numpy()


def run(root, output, seed):
    """One shared model, separate state trajectories and clocks for each panel."""
    if output.exists():
        raise FileExistsError(output)
    if not torch.cuda.is_available():
        raise RuntimeError("The training response benchmark requires a CUDA device")
    torch.set_num_threads(1)
    panels = {key: panel(root, key) for key in ("mixed", "coast")}
    return _experiment(panels, output, seed)


def _experiment(panels, output, seed):
    _check_separation(panels)
    start = time.monotonic()
    regions = {}
    for name, (studies, _) in panels.items():
        region = tr._Region(studies, device="cuda:0", pretrain=True)
        region.prepare_routing(required="cuda:0")
        regions[name] = region
    studies = [s for region in regions.values() for s in region.studies]
    output.mkdir(parents=True)
    metadata = {
        "seed": seed,
        "runoff_passes": PASSES,
        "refinement_passes": REFINEMENT,
        "filter_hours": TAPS,
        "device": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "panels": {
            key: {
                "fingerprint": region.input_signature,
                "gauges": panels[key][1],
                "start": str(region.first.domain.times[region.first.train.start]),
                "hours": region.first.train.stop - region.first.train.start,
            }
            for key, region in regions.items()
        },
    }
    (output / "inputs.json").write_text(json.dumps(metadata, indent=2) + "\n")
    torch.manual_seed(seed)
    model = new_regional_model(studies).to("cuda:0")
    with tr._recurrent_precision({"cudnn_rnn_precision": "ieee"}):
        history = warm_start(model, studies, seed)
    pd.DataFrame(history).to_csv(output / "warm_start.csv", index=False)
    _score(model, panels, regions, output / "runoff")
    kernels = _fit_filters(panels, output)
    print("Refining local runoff with fixed travel times", flush=True)
    with tr._recurrent_precision({"cudnn_rnn_precision": "ieee"}):
        refinement = refine(model, studies, seed, kernels)
    pd.DataFrame(refinement).to_csv(output / "refinement.csv", index=False)
    final = _score(model, panels, regions, output / "refined")
    elapsed = time.monotonic() - start
    summary = {
        "seconds_after_load": elapsed,
        "passed": int(final.passed.sum()),
        "gauges": len(final),
        "median_nse": float(final.nse.median()),
        "median_absolute_bias_pct": float(final.volume_bias_pct.abs().median()),
        "digest": model.digest().hex(),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"Shared model passed {final.passed.sum()}/{len(final)} fitting gauges",
        flush=True,
    )
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New experiment directory")
    parser.add_argument("--data-root", type=Path, default=Path("/data/ngen"))
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    run(args.data_root, args.output, args.seed)


if __name__ == "__main__":
    main()
