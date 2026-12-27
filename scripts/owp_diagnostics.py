"""Local runoff and training signal audits, outside the training loss."""

from __future__ import annotations

from copy import deepcopy

import pandas as pd
import torch

from neuralngen.distributed import training as tr
from neuralngen.distributed.diagnostics import FittingReplay, routing_contrast
from neuralngen.distributed.optimization import upstream_weights

TEMPERATURES_K = (278, 288)
DRY_RATE = 0.1


class SignalAudit:
    """Track access to gauge supervision during an actual optimizer pass.

    Each divide feeds one source outlet. Count a window if at least one of
    its current or antecedent runoff hours contributes a derivative above a
    relative threshold, separately before and through the nonnegative head.
    A gradient need not improve that divide after a shared parameter update.
    """

    def __init__(self, areas):
        if not ((areas > 0).sum(0) == 1).all():
            raise ValueError("Signal audit requires disjoint contributing areas")
        self.gauge = areas.argmax(0)
        self.observed = torch.zeros_like(self.gauge)
        self.sensitive = torch.zeros_like(self.gauge)
        self.active = torch.zeros_like(self.gauge)
        self.depth = areas.new_zeros(len(self.gauge))
        self.unreached = torch.zeros_like(self.depth)

    def observe(self, runoff, labels):
        positive = runoff.detach() > 0
        valid = labels.isfinite()
        available = valid.any(1)[self.gauge]
        mm = labels.masked_fill(~valid, 0.0).sum(1)[self.gauge]

        @torch.no_grad()
        def record(gradient):
            # Suppress roundoff from FFT arithmetic on the discarded prefix.
            size = gradient.abs()
            signal = size > 1e-8 * size.amax(dim=1, keepdim=True)
            reaches = (positive & signal).any(1) & available
            self.observed.add_(available)
            self.sensitive.add_(signal.any(1) & available)
            self.active.add_(reaches)
            self.depth.add_(mm)
            self.unreached.add_(mm.masked_fill(reaches, 0.0))

        runoff.register_hook(record)

    def table(self, studies):
        ids = [
            ((s.camels_source or {}).get("gauge_id", s.gauges[0].location_id), name)
            for s in studies
            for name in s.domain.network.divide_ids
        ]
        df = pd.DataFrame(ids, columns=["gauge_id", "divide_id"])
        df["observed_windows"] = self.observed.cpu().numpy()
        df["signal_windows"] = self.sensitive.cpu().numpy()
        df["positive_signal_windows"] = self.active.cpu().numpy()
        df["observed_gauge_mm"] = self.depth.cpu().numpy()
        df["gauge_mm_without_positive_signal"] = self.unreached.cpu().numpy()
        return df


@torch.no_grad()
def dry_recession(model, attributes, state):
    """Branch after fitting. The observed-weather trajectory is untouched."""
    if model.training or model.network.dropout.training:
        raise ValueError("Dry diagnostics require frozen inference")
    weather = attributes.new_zeros((len(attributes), 168, 2))
    rows = {}
    last = []
    for kelvin in TEMPERATURES_K:
        weather[:, :, 1] = kelvin
        branch = state
        for week in range(1, 14):
            out, branch = model(weather, attributes, branch)
            if not torch.isfinite(out).all() or any(
                not z.isfinite().all() for z in branch
            ):
                raise FloatingPointError("Nonfinite state during dry-weather audit")
            if week in (4, 13):
                rate = out.double().mean(1).cpu()
                rows[f"dry_{kelvin}K_week{week}_mm_h"] = rate.numpy()
                if week == 13:
                    last.append(rate)
    rows["dry_week13_max_mm_h"] = torch.stack(last).amax(0).numpy()
    return rows


class RunoffAudit(FittingReplay):
    """Collect pre-channel spatial volumes and the final two recurrent states."""

    def __init__(self, study):
        super().__init__(study, projection=upstream_weights([study]))
        self.validation_direct = torch.full_like(
            study.observed[:, study.validation], torch.nan, dtype=torch.double
        )
        self.validation_routed = torch.full_like(self.validation_direct, torch.nan)
        n = len(study.domain.network)
        self.runoff = torch.zeros(n, dtype=torch.double)
        self.active = torch.zeros(n, dtype=torch.long)
        self.boundary = None
        self.count = 0

    def record(self, chunk, output):
        if chunk.start >= self.study.validation.start:
            start = self.study.validation.start
            dst = slice(chunk.start - start, chunk.stop - start)
            self.validation_direct[:, dst] = (
                self.projection @ output.local_mm_h.double()
            )
            self.validation_routed[:, dst] = self.study.gauge_discharge(
                output.discharge_m3s
            )
            return
        super().record(chunk, output)
        period = self.study.train
        first = max(chunk.start, period.start)
        last = min(chunk.stop, period.stop)
        if first >= last:
            return
        y = output.local_mm_h[:, first - chunk.start : last - chunk.start]
        self.runoff += y.sum(1, dtype=torch.double)
        self.active += (y > 0).sum(1)
        self.count += last - first
        if chunk.stop == period.stop:
            self.boundary = tuple(x.detach().cpu() for x in output.state.lstm)

    def metrics(self):
        extra = routing_contrast(self.study, self.study.train, self.direct, self.pred)
        return super().metrics().merge(extra, on="location_id", validate="one_to_one")

    def validation_contrast(self):
        return routing_contrast(
            self.study,
            self.study.validation,
            self.validation_direct,
            self.validation_routed,
        )

    def table(self, model):
        s = self.study
        if self.boundary is None or self.count != s.train.stop - s.train.start:
            raise ValueError("Incomplete training history in local audit")
        precip = s.domain.forcing[:, s.train, 0].sum(1, dtype=torch.double)
        ratio = self.runoff / precip.masked_fill(precip <= 0, torch.nan)
        dry = dry_recession(model, s.domain.attributes, self.boundary)
        return pd.DataFrame(
            {
                "divide_id": s.domain.network.divide_ids,
                "gauge_id": (s.camels_source or {}).get(
                    "gauge_id", s.gauges[0].location_id
                ),
                "train_runoff_mm": self.runoff.numpy(),
                "train_precipitation_mm": precip.numpy(),
                "train_runoff_ratio": ratio.numpy(),
                "train_active_fraction": self.active.numpy() / self.count,
                "train_end_max_abs_cell": self.boundary[1]
                .abs()
                .amax(dim=(0, 2))
                .numpy(),
                **dry,
            }
        )


class RegionalStudy(tr._Region):
    """Use one frozen CPU OWP model for both channel replay and local diagnostics."""

    def validation(self, model=None, compiled=False, *, fitting_replays=None):
        if fitting_replays is not None:
            raise ValueError("The regional replay already tracks local runoff")
        frozen = (
            deepcopy(self.local if model is None else model)
            .cpu()
            .eval()
            .requires_grad_(False)
        )
        audits = [RunoffAudit(s) for s in self.studies]
        result = super().validation(frozen, compiled, fitting_replays=audits)
        tables = pd.concat([a.table(frozen) for a in audits], ignore_index=True)
        details = result.divides.merge(
            tables, on="divide_id", validate="one_to_one", how="left"
        )
        if details.gauge_id.isna().any() or len(tables) != len(details):
            raise ValueError("Unmatched validation catchment in runoff audit")
        # These are prompts for review. Snow or delayed groundwater release
        # can support runoff during dry months and across annual boundaries.
        details["dry_flag"] = details.dry_week13_max_mm_h > DRY_RATE
        details["sustained_excess"] = (
            details.train_runoff_mm > details.train_precipitation_mm
        ) & (details.local_runoff_mm > details.precipitation_mm)
        contrast = pd.concat(
            [a.validation_contrast() for a in audits], ignore_index=True
        )
        metrics = result.metrics.merge(
            contrast, on="location_id", validate="one_to_one"
        )
        if len(metrics) != len(result.metrics) or len(contrast) != len(metrics):
            raise ValueError("Gauge mismatch in pre-channel validation comparison")
        return result._replace(divides=details, metrics=metrics)


def audit_summary(table):
    return {
        "dry_flag_divides": int(table.dry_flag.sum()),
        "max_dry_week13_mm_h": float(table.dry_week13_max_mm_h.max()),
        "sustained_excess_divides": int(table.sustained_excess.sum()),
        "inactive_train_divides": int((table.train_active_fraction == 0).sum()),
        "sparse_train_divides": int((table.train_active_fraction < 0.01).sum()),
    }


@torch.no_grad()
def transfer_check(model):
    """Give a receiving host two small, reproducible pre-channel hydrographs.

    These synthetic inputs contain no source or target observations. One
    storm crosses the weekly boundary to expose an unintended state reset.
    """
    if model.training:
        raise ValueError("Transfer examples require the frozen model")
    rows = []
    for name, area, elevation, slope, temperature in (
        ("low", 3.6, 150.0, 12.0, 285.0),
        ("high", 9.0, 1600.0, 85.0, 268.0),
    ):
        attrs = torch.tensor([[elevation, slope]], dtype=torch.double)
        weather = torch.zeros((1, 336, 2), dtype=torch.double)
        weather[0, :, 1] = temperature
        weather[0, 120:240, 1] += torch.linspace(0, 12, 120, dtype=torch.double)
        weather[0, 240:, 1] += 12
        weather[0, 24:36, 0] = 1.5
        weather[0, 162:174, 0] = 3.0
        weather[0, 240:246, 0] = 2.0
        depth, _ = model(weather, attrs)
        if not depth.isfinite().all():
            raise FloatingPointError("Nonfinite synthetic handoff example")
        rows.append(
            pd.DataFrame(
                {
                    "site": name,
                    "hour": range(336),
                    "area_km2": area,
                    "elev_mean": elevation,
                    "slope_mean": slope,
                    "APCP_surface": weather[0, :, 0].numpy(),
                    "TMP_2maboveground": weather[0, :, 1].numpy(),
                    "local_runoff_mm_h": depth[0].double().numpy(),
                    "lateral_m3_s": (depth[0].double() * area / 3.6).numpy(),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def write_review(run, selected, record):
    """Identify the local model, its transforms and divides requiring inspection.

    The source-only review travels separately from the inference bundle. No
    channel approximation or holdout metric can enter the exported LSTM.
    """
    from neuralngen.distributed.owp import DYNAMIC_INPUTS, OWPLSTM, STATIC_ATTRIBUTES

    model = OWPLSTM.from_owp(selected).requires_grad_(False)
    if (
        model.fit_signature != record["fingerprint"]
        or model.source_epoch != record["best_epoch"]
    ):
        raise ValueError("Selected regional model and fitting record disagree")
    frame = pd.read_csv(
        selected.parent / "validation_divides.csv",
        dtype={"divide_id": str, "gauge_id": str},
        float_precision="round_trip",
    )
    if frame.divide_id.duplicated().any() or frame.gauge_id.isna().any():
        raise ValueError("Ambiguous divide inventory in selected export")
    audit = audit_summary(frame)
    winner = record["history"][record["best_epoch"] - 1]
    if any(v != winner[k] for k, v in audit.items()):
        raise ValueError("Selected catchment audit disagrees with frozen replay")
    # Percentage of the outlet's contributing area flagged by each check.
    frame["inactive"] = frame.train_active_fraction == 0
    frame["sparse"] = frame.train_active_fraction < 0.01
    flags = ["dry_flag", "sustained_excess", "inactive", "sparse"]
    rows = []
    for g, d in frame.groupby("gauge_id"):
        area = d.area_km2.sum()
        rows.append(
            {
                "gauge_id": g,
                "divides": len(d),
                "area_km2": area,
                "max_train_ratio": d.train_runoff_ratio.max(),
                "max_validation_ratio": d.runoff_ratio.max(),
                "max_dry_week13_mm_h": d.dry_week13_max_mm_h.max(),
                **{
                    f"{key}_area_pct": 100 * d.loc[d[key], "area_km2"].sum() / area
                    for key in flags
                },
            }
        )
    tr._write_csv(run / "source_audit.csv", pd.DataFrame(rows))
    flagged = frame.loc[frame[flags].any(axis=1)]
    tr._write_csv(run / "review_divides.csv", flagged)
    tr._write_csv(run / "transfer_check.csv", transfer_check(model))
    tr._write_json(
        run / "handoff.json",
        {
            "model_sha256": model.digest().hex(),
            "selected_epoch": model.source_epoch,
            "pass_count": winner["pass_count"],
            "source_validation": {
                k: winner[k]
                for k in ("passed_gauges", "median_nse", "median_abs_bias_pct")
            },
            "local_model_files": [
                p.relative_to(run.resolve()).as_posix() for p in model.source_files
            ],
            "input_units": dict(
                zip((*DYNAMIC_INPUTS, *STATIC_ATTRIBUTES), ("mm/h", "K", "m", "m/km"))
            ),
            "output": "Nonnegative local runoff depth in mm/h before channel routing",
            "state": "Carry hidden and cell tensors hourly for each divide in fixed order",
            "parity_check": {
                "file": "transfer_check.csv",
                "inputs": "Two synthetic sites. Initialize each at zero, then advance one hour per row.",
                "expected": "Compare local_runoff_mm_h and lateral_m3_s before channel routing.",
            },
            "runoff_audit": audit,
            "dry_stress": {
                "air_temperatures_k": list(TEMPERATURES_K),
                "weeks": 13,
                "review_final_week_above_mm_h": DRY_RATE,
            },
            "review_divides": len(flagged),
            "audit_scope": "Model response screening at source divides. Local correctness requires independent evidence.",
        },
    )
    print(
        f"Local runoff review covers {len(frame)} divides. "
        f"{len(flagged)} flagged in {run / 'review_divides.csv'}.",
        flush=True,
    )
