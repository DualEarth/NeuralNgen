"""Attribute changes between the matched pilot screen and regional training.

Starting from the same archive and seed, fit both sets of hydraulic responses
with the production Panel and unchanged optimizer. No score is used to choose
a pass. Compare every pass and final tensor with both independent jobs.
"""

import pandas as pd
import torch
from owp_regional import DROPOUT, Panel, RegionalStudy, recipe
from panels import HERE, OUT, panel
from replay import log
from verify_workflow import RUN, prepare

from neuralngen.distributed import training as tr


def compare_inputs(studies, reference):
    for a, b in zip(studies, reference, strict=True):
        assert a.domain.network.divide_ids == b.domain.network.divide_ids
        assert a.train == b.train and a.validation == b.validation
        assert a.domain.times.equals(b.domain.times)
        for first, second in [
            (a.observed, b.observed),
            (
                a.domain.forcing[:, : a.validation.stop],
                b.domain.forcing[:, : a.validation.stop],
            ),
            (a.domain.attributes, b.domain.attributes),
            (a.observed_depth(), b.observed_depth()),
        ]:
            torch.testing.assert_close(first, second, rtol=0, atol=0, equal_nan=True)


def compare_weights(model, ref):
    assert set(model.state_dict()) == set(ref)
    worst = 0.0
    numerator = denominator = 0.0
    own = dict(model.named_parameters())
    for k, v in model.state_dict().items():
        d = v.cpu().double() - ref[k].double()
        if k not in own:
            assert torch.equal(v.cpu(), ref[k])
            continue
        worst = max(worst, float(d.abs().max()))
        numerator += float(d.square().sum())
        denominator += float(ref[k].double().square().sum())
    return worst, (numerator / denominator) ** 0.5


def fitted(studies, curves, saved, tag, reference, weights):
    torch.manual_seed(tr.SEED)
    region = RegionalStudy(studies, device="cuda", response_recipe=recipe())
    model = region.local
    model.network.dropout.p = DROPOUT
    assert region.signature == saved["fingerprint"]
    assert all(
        src["case"] == sig
        for src, sig in zip(saved["travel"], region.signatures, strict=True)
    )
    task = Panel(region, curves)
    optimizer = torch.optim.Adam(model.parameters())
    results = []
    with tr._recurrent_precision(saved):
        for idx, row in enumerate(reference.itertuples(), 1):
            stats = task.fit_pass(model, optimizer, idx)
            assert stats["updates"] == row.updates == 522
            assert stats["pass_count"] == row.pass_count == idx
            assert abs(stats["rate"] - row.rate) < 1e-15
            expected = row.mean_loss if hasattr(row, "mean_loss") else row.loss
            results.append(
                {
                    "response": tag,
                    "pass_count": idx,
                    "loss": stats["mean_loss"],
                    "reference_loss": expected,
                    "loss_difference": stats["mean_loss"] - expected,
                    "clip_count_change": stats["clipped"] - row.clipped,
                    "zero_gradient": stats["zero_gradient"],
                }
            )
            if idx == 1 or idx % 3 == 0:
                log(tag, idx, results[-1])
    assert len(results) == 14
    with torch.no_grad():
        for key, ref in weights.items():
            worst, rel = compare_weights(model, ref)
            log(tag, key, worst, rel)
            results[-1][f"max_abs_vs_{key}"] = worst
            results[-1][f"relative_norm_vs_{key}"] = rel
        assert torch.equal(torch.cuda.get_rng_state(), saved["progress"]["cuda_rng"])
    return results


def main():
    torch.set_num_threads(1)
    source, _ = prepare()
    (reference, original), _ = panel("pilot", "decade")
    compare_inputs(source, reference)
    saved = torch.load(RUN / "latest.pt", map_location="cpu", weights_only=True)
    updated = torch.cat([s["curves"] for s in saved["travel"]], dim=1)
    assert original.shape == updated.shape == (3, 116, 336)
    log("largest response change", (updated - original).abs().sum(2).max().item())
    screen = OUT / "pilot_decade_carried_101_14"
    weights = {
        "screen": torch.load(
            screen / "pass14.pt", map_location="cpu", weights_only=True
        ),
        "workflow": saved["progress"]["model"],
    }
    records = []
    for tag, folder, curves in [
        ("screen", screen, original),
        ("workflow", RUN, updated),
    ]:
        rows = fitted(
            source,
            curves,
            saved,
            tag,
            pd.read_csv(folder / "passes.csv", float_precision="round_trip"),
            weights,
        )
        records.extend(rows)
        pd.DataFrame(records).to_csv(
            HERE / "replay_updates.csv", index=False, float_format="%.15g"
        )
    for row in records:
        assert abs(row["loss_difference"]) < 1e-12 and row["clip_count_change"] == 0
    assert records[13]["max_abs_vs_screen"] == 0
    assert records[27]["max_abs_vs_workflow"] == 0


if __name__ == "__main__":
    main()
