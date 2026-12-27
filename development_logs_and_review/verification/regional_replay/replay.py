"""Recompute each v10 fitting/validation hydrograph, keeping local and routed flows."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neuralngen.distributed import training as tr
from neuralngen.distributed.data import load_study
from neuralngen.distributed.optimization import upstream_weights
from neuralngen.distributed.owp import OWPLSTM
from neuralngen.distributed.routing import SaintVenant, route_cuda_group

BASE = Path(__file__).resolve().parents[3]
SOURCE = BASE / "runs/owp_snow_distributed_v10"
OUT = BASE / "runs/regional_v11"
PLAN = Path("/data/ngen/owp_snow/manifest.json")
CHECKS = {1: 72, 2: 144, 3: 162}


def log(*args):
    print(time.strftime("%H:%M:%S", time.gmtime()), *args, flush=True)


def save(path, **arrays):
    path.parent.mkdir(exist_ok=True, parents=True)
    tr._write_file(path, lambda p: np.savez(p, **arrays))


def sources():
    meta = json.loads((SOURCE / "study.json").read_text())
    manifest = json.loads(PLAN.read_text())
    train = manifest["train"]
    assert len(train) == 41 and not train.keys() & manifest["holdout"].keys()
    assert [m["camels_hourly"]["gauge_id"] for m in meta["basins"]] == list(train)

    def read(item):
        g, info = item
        study = load_study(train[g])
        assert study.camels_source["gauge_id"] == g and len(study.gauges) == 1
        assert tr._fingerprint(study) == info["case_signature"]
        assert study.train == slice(744, 24816) and study.validation == slice(
            24816, 33600
        )
        return g, study

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(read, zip(train, meta["basins"])))


def model_for(epoch):
    model = (
        OWPLSTM.from_owp(SOURCE / f"epoch-{epoch:03d}/config.yml")
        .cpu()
        .eval()
        .requires_grad_(False)
    )
    assert (
        model.fit_signature
        == json.loads((SOURCE / "study.json").read_text())["fingerprint"]
    )
    assert model.source_epoch == epoch
    return model


def capture_local(epoch, studies, *, reference=False):
    # Under no_grad the CPU LSTM still uses a slightly different arithmetic
    # path with gradient-capable parameters. Match the training replay exactly
    # and keep a second deployable run for a direct sensitivity comparison.
    model = model_for(epoch).requires_grad_(reference)
    suffix = "reference" if reference else "local"
    digest = model.digest().hex()

    def forward(pair):
        g, s = pair
        path = OUT / f"e{epoch}/{g}_{suffix}.npz"
        if path.is_file():
            with np.load(path) as data:
                assert data["digest"].item() == digest and data[
                    "signature"
                ].item() == tr._fingerprint(s)
            return
        state = None
        q = []
        with torch.no_grad():
            for a, b in ((0, s.train.stop), (s.validation.start, s.validation.stop)):
                for cut in tr._chunks(a, b):
                    pred, state = model(
                        s.domain.forcing[:, cut], s.domain.attributes, state
                    )
                    q.append(pred)
        local = torch.cat(q, dim=1)
        assert local.shape == (len(s.domain.network), s.validation.stop)
        assert local.min() >= 0 and local.isfinite().all()
        w = upstream_weights([s])
        area = s.gauges[0].area_km2
        assert torch.equal(
            s.domain.forcing, s.domain.forcing[:1].expand_as(s.domain.forcing)
        )
        save(
            path,
            digest=digest,
            signature=tr._fingerprint(s),
            gauge=g,
            time=s.domain.times[: s.validation.stop]
            .to_numpy()
            .astype("datetime64[ns]"),
            location=s.gauges[0].location_id,
            observed=s.observed[0, : s.validation.stop].numpy(),
            local=local.numpy(),
            direct=(w @ local.double())[0].numpy() * area / 3.6,
            weather=s.domain.forcing[0, : s.validation.stop].numpy(),
            attributes=s.domain.attributes.numpy(),
            divide=np.array(s.domain.network.divide_ids),
            weights=w[0].numpy(),
            area=area,
        )

    log("local", epoch, digest)
    # Run small and large basins concurrently, starting with the biggest.
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(
            pool.map(
                forward,
                sorted(studies.items(), key=lambda p: -len(p[1].domain.network)),
            )
        )
    log("local done", epoch)


def verify(s, q, epoch, refs):
    for a, ref in zip((s.train, s.validation), refs):
        row = ref.loc[(epoch, s.gauges[0].location_id)]
        obs = s.observed[0, a].numpy()
        valid = np.isfinite(obs)
        y, u = obs[valid], q[a][valid]
        err = u - y
        nse = 1 - np.mean(err**2) / np.var(y)
        bias = 100 * err.sum() / y.sum()
        rmse = np.sqrt((err**2).mean())
        np.testing.assert_allclose(
            [nse, bias, rmse],
            [row.nse, row.volume_bias_pct, row.rmse_m3s],
            rtol=1e-9,
            atol=2e-10,
        )
        assert len(y) == row.valid


@torch.no_grad()
def route(epoch, studies, batch_size):
    model = model_for(epoch)
    digest = model.digest().hex()
    refs = [
        pd.read_csv(
            SOURCE / f"{p}_history.csv", float_precision="round_trip"
        ).set_index(["epoch", "location_id"])
        for p in ("fitting", "validation")
    ]
    entries = []
    for g, s in studies.items():
        saved = OUT / f"e{epoch}/{g}.npz"
        pending = OUT / f"e{epoch}/pending/{g}.npz"
        if saved.is_file() or pending.is_file():
            with np.load(saved if saved.is_file() else pending) as data:
                assert data["digest"].item() == digest and data[
                    "signature"
                ].item() == tr._fingerprint(s)
                verify(s, data["q"], epoch, refs)
            if not saved.is_file():
                pending.replace(saved)
            continue
        ch = SaintVenant(s.domain.network).eval()
        ch.prepare_cuda(torch.device("cuda:0"))
        entries.append((g, s, ch))
    for offset in range(0, len(entries), batch_size):
        batch = entries[offset : offset + batch_size]
        channels = [ch for _, _, ch in batch]
        lat = []
        hours = batch[0][1].validation.stop
        flows = np.zeros((len(batch), hours))
        balance = np.zeros_like(flows)
        steps = []
        for g, s, ch in batch:
            with np.load(OUT / f"e{epoch}/{g}_reference.npz") as data:
                assert digest == data["digest"].item()
                depth = torch.from_numpy(data["local"])
                area = torch.tensor(s.domain.network.area_km2, dtype=torch.double)
                lat.append(depth * (area[:, None] / 3.6))
        states = [None] * len(batch)
        start = time.monotonic()
        log(
            "begin",
            epoch,
            offset,
            [g for g, _, _ in batch],
            sum(ch.dx.numel() for ch in channels),
        )
        for cut in tr._chunks(0, hours):
            routed = route_cuda_group(channels, [x[:, cut] for x in lat], states)
            steps.append([r.steps for r in routed])
            for i, ((g, s, ch), r) in enumerate(zip(batch, routed)):
                flows[i, cut] = s.gauge_discharge(r.discharge)[0].numpy()
                balance[i, cut] = r.residual.numpy()
                states[i] = r.state
            if cut.stop % 3360 == 0:
                log(
                    "progress",
                    epoch,
                    offset,
                    cut.stop,
                    "s",
                    round(time.monotonic() - start, 2),
                )
        for i, (g, s, ch) in enumerate(batch):
            save(
                OUT / f"e{epoch}/pending/{g}.npz",
                q=flows[i],
                residual=balance[i],
                steps=np.array(steps)[:, i],
                cells=ch.dx.numel(),
                gauge=g,
                digest=digest,
                signature=tr._fingerprint(s),
            )
        for i, (g, s, ch) in enumerate(batch):
            verify(s, flows[i], epoch, refs)
            (OUT / f"e{epoch}/pending/{g}.npz").replace(OUT / f"e{epoch}/{g}.npz")
        log("verified", epoch, offset, round(time.monotonic() - start, 2))
    log("complete", epoch)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("local", "reference", "route"))
    parser.add_argument("epochs", nargs="+", type=int, choices=CHECKS)
    parser.add_argument("--group", type=int, default=14)
    args = parser.parse_args()
    torch.set_num_threads(1)
    studies = sources()
    log("verified sources", len(studies))
    for epoch in args.epochs:
        if args.mode in ("local", "reference"):
            capture_local(epoch, studies, reference=args.mode == "reference")
            (OUT / f"e{epoch}/{args.mode}.done").touch()
        else:
            route(epoch, studies, args.group)


if __name__ == "__main__":
    main()
