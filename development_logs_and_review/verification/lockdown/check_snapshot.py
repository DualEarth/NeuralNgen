"""Check the reviewed regional source and, when present, the original selected fit."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "runs/ngiab_regional_v1"
SOURCES = "ad85d0c94292d45c8455a9b2ef601820fc65bff9e50dafac3afea72dd1987b8f"
EXPORT = "673dbf86baa3b1ab152cc0a38223fff556623547f886f8aafbbaf80f23836641"
MODEL = "7990756585dfff530f5cbf0e441a5d5b0b4d5f3f202df774b2a86e770b32714f"
FIT = "feffab5799512c370590f331b9af08a94e191407ba18c4f21e4c1f54961718b7"


def verify_files(root, manifest, digest):
    """Check the list itself before resolving any of its relative paths."""
    data = (HERE / manifest).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"Changed checksum list: {manifest}")
    lines = data.decode("utf-8").splitlines()
    failures = []
    for line in lines:
        expected, name = line.split("  ", 1)
        path = root / name
        if not path.is_file():
            failures.append(f"Missing file: {path}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            failures.append(f"Changed file: {path}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"{manifest} verified {len(lines)} files.")


def verify_model():
    verify_files(RUN / "epoch-003", "export.sha256", EXPORT)
    sys.path.insert(0, str(ROOT / "src"))
    from neuralngen.distributed.owp import OWPLSTM

    best = json.loads((RUN / "best.json").read_text(encoding="utf-8"))
    handoff = json.loads((RUN / "handoff.json").read_text(encoding="utf-8"))
    model = OWPLSTM.from_owp(RUN / "epoch-003/config.yml")
    if (
        best["config"] != "epoch-003/config.yml"
        or best["epoch"] != 3
        or handoff["selected_epoch"] != 3
        or handoff["pass_count"] != 14
        or handoff["model_sha256"] != MODEL
        or model.source_epoch != 3
        or model.fit_signature != FIT
        or model.digest().hex() != MODEL
    ):
        raise SystemExit(
            "Selection, fit signature or model differs from the reviewed fit."
        )
    print(f"Pass 14, export 003, weights and scalers verified. SHA256 {MODEL}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-model", action="store_true", help="Fail if the run is absent."
    )
    args = parser.parse_args()
    verify_files(ROOT, "sources.sha256", SOURCES)
    if RUN.exists():
        verify_model()
    elif args.require_model:
        raise SystemExit(f"Missing run: {RUN}")
    else:
        print(f"Model check skipped. No run at {RUN}.")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
