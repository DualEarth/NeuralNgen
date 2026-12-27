"""Run the hourly distributed training and deployment workflow."""

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch

from .data import load_domain, load_routing_domain, load_study
from .deployment import replay_native
from .example import write_example
from .owp import OWPLSTM, STATIC_ATTRIBUTES
from .training import (
    EPOCHS,
    DistributedLSTM,
    check_test_period,
    evaluate,
    simulate,
    train,
)

_DATE = "%Y-%m-%d %H:%M:%S"


@contextmanager
def _publish(directory):
    """Make the entire result visible only after all files close successfully."""
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as work:
        staged = Path(work) / "result"
        staged.mkdir()
        yield staged
        if directory.exists() or directory.is_symlink():
            raise FileExistsError(directory)
        staged.rename(directory)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m neuralngen.distributed", description=__doc__
    )
    sub = parser.add_subparsers(dest="command", required=True)
    example = sub.add_parser(
        "example", help="Generate synthetic forcing and observations"
    )
    example.add_argument("directory", type=Path)
    for command, description in [
        ("train", "Fit the local OWP model against routed observations"),
        ("test", "Evaluate a selected OWP bundle on the test period"),
        ("route", "Route local catchment CSVs from the generated NextGen realization"),
        ("predict", "Generate local and routed time series without observations"),
        ("realization", "Prepare a native NextGen catchment BMI realization"),
    ]:
        cmd = sub.add_parser(command, help=description)
        cmd.add_argument("case", type=Path)
        if command == "test":
            cmd.add_argument(
                "--device",
                choices=("cpu", "cuda"),
                default="cpu",
                help="Hydraulic solver device. The OWP deployment LSTM stays on CPU.",
            )
        if command == "train":
            cmd.add_argument(
                "other_cases",
                nargs="*",
                type=Path,
                metavar="CASE",
                help="Additional disjoint basins on the same training clock",
            )
            cmd.add_argument("--epochs", type=int, default=EPOCHS)
            cmd.add_argument(
                "--pooled-depth-after",
                type=int,
                metavar="EPOCH",
                help="Use the pooled depth scale for regional updates after EPOCH. Validation keeps the gauge scales.",
            )
            cmd.add_argument(
                "--device",
                choices=("cpu", "cuda"),
                default="cpu",
                help="Training device. CUDA also accelerates routing after a numerical check.",
            )
            cmd.add_argument("--resume", action="store_true")
            cmd.add_argument(
                "--fine-tune",
                type=Path,
                metavar="PARENT_CONFIG",
                help="Adapt a selected local OWP bundle to one study. Repeat on resume.",
            )
        elif command == "route":
            cmd.add_argument("outputs", type=Path)
            cmd.add_argument(
                "--resume",
                type=Path,
                metavar="CHANNEL_STATE",
                help="Continue from the previous channel checkpoint",
            )
        else:
            cmd.add_argument("model_config", type=Path)
        cmd.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.command == "example":
        print(write_example(args.directory))
        return
    if args.command == "train":
        print(
            train(
                [load_study(p) for p in (args.case, *args.other_cases)],
                args.directory,
                epochs=args.epochs,
                resume=args.resume,
                device=args.device,
                fine_tune=args.fine_tune,
                pooled_depth_after=args.pooled_depth_after,
            )
        )
        return
    if args.command == "route":
        domain = load_routing_domain(args.case)
        _route(domain, args.outputs, args.directory, args.resume)
        return
    if args.command == "test":
        model = OWPLSTM.from_owp(args.model_config)
        study = load_study(args.case)
        if not check_test_period(study, args.model_config):
            print(
                "No selection metadata. Verify the model cutoff before interpreting test scores.",
                file=sys.stderr,
            )
        _check_attributes(study.domain, args.model_config)
        system = DistributedLSTM(model, study.domain)
        if args.device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested but is unavailable")
            system.channel.prepare_cuda(
                torch.device("cuda", torch.cuda.current_device())
            )
        result = evaluate(system, study, period="test")
        with _publish(args.directory) as staged:
            result.metrics.to_csv(staged / "metrics.csv", index=False)
            result.series.to_csv(
                staged / "predictions.csv", index=False, date_format=_DATE
            )
            result.divides.to_csv(staged / "divides.csv", index=False)
        print(result.metrics.to_string(index=False))
        return
    domain = load_domain(args.case)
    _check_attributes(domain, args.model_config)
    if args.command == "realization":
        from .bmi import _write_realization

        net = domain.network
        selectors = {
            "divides.txt": net.divide_ids,
            "nexuses.txt": tuple(dict.fromkeys(net.nexus_ids)),
        }
        for name, ids in selectors.items():
            if any(
                "," in key or any(c.isspace() for c in key) or key == "all"
                for key in ids
            ):
                raise ValueError(f"Invalid NextGen subset IDs in {name}")
        realization = _write_realization(
            args.directory,
            args.model_config,
            domain.records(),
            domain.times,
            domain.forcing.numpy(),
            selectors,
        )
        print(realization)
        return
    system = DistributedLSTM(OWPLSTM.from_owp(args.model_config), domain)
    with _publish(args.directory) as staged, _predictions(staged, domain) as write:
        for chunk, out in simulate(system, domain, slice(0, len(domain.times))):
            write(
                domain.times[chunk], out.local_mm_h, out.discharge_m3s, out.residual_m3
            )


def _check_attributes(domain, config):
    """Flag extrapolation once per deployment, without clipping new terrain."""
    path = config.parent / "selection.json"
    if not path.exists():
        return
    ranges = json.loads(path.read_text(encoding="utf8")).get(
        "training_attribute_ranges"
    )
    if ranges is None:
        return
    for name, column in zip(STATIC_ATTRIBUTES, domain.attributes.T):
        lo, hi = ranges[name]
        outside = (column < lo) | (column > hi)
        if outside.any():
            first = domain.network.divide_ids[outside.nonzero()[0].item()]
            print(
                f"{name} outside training range [{lo:g}, {hi:g}] for "
                f"{outside.sum().item()}/{len(column)} divides including {first}. "
                "Verify terrain units and transfer performance.",
                file=sys.stderr,
            )


def _route(domain, outputs, directory, resume):
    with _publish(directory) as staged, _predictions(staged, domain) as write:
        for block in replay_native(domain, outputs, resume=resume):
            write(
                block.times,
                block.local_mm_h,
                block.result.discharge,
                block.result.residual,
            )
        block.save(staged / "channel.bin")


@contextmanager
def _predictions(directory, domain):
    """Stream both CSVs into a single unpublished output directory."""
    detail = directory / "predictions.csv"
    total = directory / "outlet.csv"
    terminal = [i for i, dst in enumerate(domain.network.downstream) if dst == -1]
    area = torch.tensor(domain.network.area_km2, dtype=torch.double, device="cpu")[
        :, None
    ]
    worst = 0.0
    header = True
    with detail.open("x") as stream, total.open("x") as outlet:

        def write(dates, depth, discharge, residual):
            nonlocal worst, header
            _write_frame(stream, domain, dates, depth, discharge, header)
            q = discharge[terminal].sum(0)
            inflow = (depth * (area / 3.6)).sum(0)
            pd.DataFrame(
                {
                    "time": dates,
                    "total_lateral_m3s": inflow.numpy(),
                    "outlet_m3s": q.numpy(),
                    "balance_error_m3": residual.numpy(),
                }
            ).to_csv(outlet, index=False, header=header, date_format=_DATE)
            worst = max(worst, residual.abs().max().item())
            header = False

        yield write
    if header:
        raise ValueError("No prediction intervals")
    print(f"Maximum hourly balance error {worst:.3g} m³")


def _write_frame(stream, domain, dates, depth, discharge, header):
    rows = pd.concat(
        [
            pd.DataFrame(
                {
                    "time": dates,
                    "divide_id": d,
                    "reach_id": r,
                    "local_mm_h": depth[i].numpy(),
                    "discharge_m3s": discharge[i].numpy(),
                }
            )
            for i, (d, r) in enumerate(
                zip(domain.network.divide_ids, domain.network.reach_ids)
            )
        ]
    )
    rows.to_csv(stream, index=False, header=header, date_format=_DATE)


if __name__ == "__main__":
    main()
