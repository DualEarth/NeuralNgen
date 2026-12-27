"""Verify the code used for the regional review without importing a model.

The hashes are supplementary provenance. Launch and resume use the workflow's
own snapshots. The report remains readable with later software revisions.
"""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
INDEX = HERE / "reviewed_files.csv"


def inventory():
    roots = [
        REPO / "src/neuralngen",
        REPO / "scripts",
        REPO / "tests",
        REPO / "configs/owp_snow",
        *HERE.parent.glob("regional_*/"),
    ]
    files = {REPO / "pyproject.toml"}
    for root in roots:
        for p in root.rglob("*"):
            if (
                p.is_file()
                and p.suffix
                in {
                    ".cu",
                    ".py",
                    ".sh",
                    ".f90",
                    ".yml",
                    ".txt",
                }
                and p.name != "integration.txt"
            ):
                files.add(p)
    for p in sorted(files):
        yield p.relative_to(REPO).as_posix(), sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true")
    opts = parser.parse_args()
    if opts.capture:
        with INDEX.open("x", newline="") as fp:
            writer = csv.writer(fp, lineterminator="\n")
            writer.writerow(["file", "sha256"])
            writer.writerows(inventory())
    with INDEX.open() as fp:
        rows = list(csv.DictReader(fp))
    failed = []
    for row in rows:
        path = REPO / row["file"]
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            failed.append(row["file"])
    if failed:
        raise SystemExit("Missing or changed reviewed files\n" + "\n".join(failed))
    print("Verified", len(rows), "reviewed code, test and configuration files.")


if __name__ == "__main__":
    main()
