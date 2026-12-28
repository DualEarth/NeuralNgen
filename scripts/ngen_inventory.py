"""Report allocated storage by data collection, including directory blocks.

Run on Linux with the default roots or provide paths in the desired order.
Only metadata are read. Hard links are charged to their first occurrence
(root order, then lexical traversal). Symbolic links contribute their own
blocks only. Case counts use published case.json markers, not gauge counts
or a check of input quality. For a stable snapshot, pause downloads first.
"""

import argparse
import csv
import stat
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOTS = (Path("/data/ngen"), Path("/data/CAMELS_US/hourly"))
CATEGORIES = ("fabric", "aorc_cache", "forcings", "observations", "archive", "other")


def category(path):
    """Assign one category per entry using the existing data tree conventions."""
    if "aorc" in path.parts:
        return "aorc_cache"
    if (
        "hydrofabric" in path.parts
        or path.suffix in {".gpkg", ".sqlite", ".parquet"}
        or path.name == "attributes.csv"
    ):
        return "fabric"
    if (
        path.name in {"forcings.nc", "aorc_hour_ending.nc", "storm.csv"}
        or "forcing" in path.parts
    ):
        return "forcings"
    if {"raw_usgs", "usgs_streamflow"} & set(path.parts) or path.name in {
        "observations.csv",
        "observations.json",
    }:
        return "observations"
    # CAMELS weather and the combined streamflow/NLDAS NetCDF stay together.
    if (
        any(p.startswith(("aorc_hourly", "nldas_hourly")) for p in path.parts)
        or path.name == "usgs-streamflow-nldas_hourly.nc"
    ):
        return "archive"
    return "other"


def published(path):
    if path.name != "case.json":
        return False
    # A staged .../<gauge>/tmp.../inputs directory is not yet published.
    if path.parent.name == "inputs":
        owner = path.parent.parent.name
        return owner in {"carmel", "arroyo_seco"} or (
            len(owner) == 8 and owner.isdigit()
        )
    return path.parent.parent.name == "owp_snow" and path.parent.name.isdigit()


def inventory(roots):
    """Return additive subtree rows and separate root and grand totals."""
    seen = set()
    grand = Counter()

    def walk(path):
        info = path.lstat()
        directory = stat.S_ISDIR(info.st_mode)
        if directory or info.st_nlink > 1:
            key = (info.st_dev, info.st_ino)
            if key in seen:
                return
            seen.add(key)
        yield path, info
        if directory:
            for child in sorted(path.iterdir()):
                yield from walk(child)

    for root in roots:
        groups = defaultdict(Counter)
        for path, info in walk(root):
            # Roll root-level files and the root directory itself into ".".
            relative = path.relative_to(root)
            subtree = relative if stat.S_ISDIR(info.st_mode) else relative.parent
            counts = groups[subtree.parts[0] if subtree.parts else "."]
            size = info.st_blocks * 512
            counts["allocated"] += size
            counts[category(Path(root.name) / relative)] += size
            if stat.S_ISREG(info.st_mode) and published(path):
                counts["cases"] += 1
        total = Counter()
        for label, counts in groups.items():
            total.update(counts)
            yield str(root), label, counts
        grand.update(total)
        yield str(root), "TOTAL", total
    yield "All roots", "TOTAL", grand


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="*", default=ROOTS)
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Write exact byte counts instead of Markdown in GiB",
    )
    args = parser.parse_args(argv)
    rows = list(inventory(args.roots))
    fields = ("allocated", *CATEGORIES)
    if args.csv:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["root", "subtree", "cases", *(f"{k}_bytes" for k in fields)])
        for root, group, counts in rows:
            writer.writerow(
                [root, group, counts["cases"], *(counts[k] for k in fields)]
            )
    else:
        print(
            "Allocated storage in GiB (1 GiB = 2³⁰ bytes). A dot includes root files and root directory blocks.\n"
        )
        print(
            "| Root | Subtree | Cases | Total | Fabric | AORC cache | Forcings | Observations | CAMELS archive | Other |"
        )
        print("|---|---|" + "---:|" * 8)
        for root, group, counts in rows:
            values = " | ".join(f"{counts[k] / 2**30:.6f}" for k in fields)
            print(f"| {root} | {group} | {counts['cases']} | {values} |")


if __name__ == "__main__":
    main()
