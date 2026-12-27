"""Assemble a fingerprint-checked CPU cache for the regional memory probes."""

import json
from pathlib import Path

import pandas as pd
import torch

from neuralngen.distributed import training as tr
from neuralngen.distributed.data import load_study
from neuralngen.distributed.optimization import upstream_weights
from neuralngen.distributed.owp import OWPLSTM

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT / "runs/regional_memory"
FIT = ROOT / "runs/owp_snow_distributed_v10"
SOURCE = Path("/data/ngen/owp_snow/manifest.json")
PILOT = (
    "03455500",
    "02465493",
    "08050800",
    "02395120",
    "09508300",
    "01170100",
    "11451100",
    "08082700",
)
YEAR = 24 * 365
WARM = 744
N_FIT = 24072
N_VAL = 8784
LABELS = {1: 72, 2: 144, 3: 162}


def frozen(epoch):
    model = OWPLSTM.from_owp(FIT / f"epoch-{epoch:03d}/config.yml")
    assert (
        model.fit_signature
        == json.loads((FIT / "study.json").read_text())["fingerprint"]
    )
    return model.requires_grad_(False).eval()


def prepare():
    CACHE.mkdir(exist_ok=True, parents=True)
    meta = json.loads((FIT / "study.json").read_text())
    plan = json.loads(SOURCE.read_text())
    ordered = list(plan["train"])
    assert ordered == [b["camels_hourly"]["gauge_id"] for b in meta["basins"]]
    assert len(ordered) == 41 and not set(ordered).intersection(plan["holdout"])
    dt = pd.date_range("2008-12-01", periods=WARM + N_FIT + N_VAL, freq="h")
    rows = []
    for ident, record in zip(ordered, meta["basins"]):
        study = load_study(plan["train"][ident])
        signature = tr._fingerprint(study)
        assert signature == record["case_signature"]
        assert study.camels_source["gauge_id"] == ident
        assert study.train == slice(WARM, WARM + N_FIT)
        assert study.validation == slice(WARM + N_FIT, len(dt))
        assert study.domain.times[: len(dt)].equals(dt)
        net = study.domain.network
        assert list(net.divide_ids) == record["network"]["divide_ids"]
        mask = upstream_weights([study])[0]
        areas = torch.tensor(net.area_km2, dtype=torch.double)
        torch.testing.assert_close(mask, areas / areas.sum(), rtol=1e-10, atol=1e-12)
        x = study.domain.forcing[:, : len(dt)]
        assert torch.equal(x, x[:1].expand_as(x))
        y = study.observed_depth()[0, : len(dt)].clone()
        y[:WARM] = torch.nan
        fields = {
            "gauge": ident,
            "divide": list(net.divide_ids),
            "signature": signature,
            "attributes": study.domain.attributes.clone(),
            "weights": mask,
            "weather": x[0].clone(),
            "targets": y,
        }
        assert (
            torch.isfinite(fields["attributes"]).all()
            and torch.isfinite(fields["weather"]).all()
        )
        torch.save(fields, CACHE / f"{ident}.pt")
        rows.append(
            {
                "gauge": ident,
                "location": study.gauges[0].location_id,
                "divides": len(net),
                "fit_pairs": int(y[study.train].isfinite().sum()),
                "validation_pairs": int(y[study.validation].isfinite().sum()),
                "signature": signature,
            }
        )
        print(ident, len(net), flush=True)
    frame = pd.DataFrame(rows)
    assert (
        sum(frame.divides) == 2348
        and sum(frame.fit_pairs) == 913496
        and sum(frame.validation_pairs) == 338107
    )
    frame.to_csv(HERE / "inputs.csv", index=False)
    print(
        "v10 checkpoint digests",
        {period: frozen(e).digest().hex() for e, period in LABELS.items()},
    )


def panels(gauges=None):
    records = pd.read_csv(HERE / "inputs.csv", dtype={"gauge": str}).set_index("gauge")
    for ident in records.index if gauges is None else gauges:
        row = torch.load(CACHE / f"{ident}.pt", map_location="cpu", weights_only=True)
        assert (
            row["gauge"] == ident
            and row["signature"] == records.loc[ident, "signature"]
        )
        yield row


if __name__ == "__main__":
    torch.set_num_threads(1)
    prepare()
