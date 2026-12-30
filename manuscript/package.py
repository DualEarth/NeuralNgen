"""Assemble source kits and check that each builds without the workstation data."""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

BASE = Path(__file__).resolve().parent
LOGS = BASE.parent / "development_logs_and_review"
VERIFY = LOGS / "verification"
PAPERS = {
    "technical_note": "NeuralNgen-note-source.zip",
    "owp_report": "NeuralNgen-OWP-source.zip",
    "main": "NeuralNgen-source.zip",
}


def manuscript_files(root):
    yield BASE / "compile.sh"
    yield BASE / "references.bib"
    if root != "main":
        yield BASE / "preprint.sty"
    tex = BASE / f"{root}.tex"
    yield tex
    for name in re.findall(r"\\input\{([a-z_]+)\}", tex.read_text()):
        yield BASE / f"{name}.tex"
    yield BASE / "plot_ngiab.py"
    if root == "main":
        yield BASE / "make_figures.py"
        yield BASE / "plot_transfer.py"
        yield from (BASE / "figures").glob("*.pdf")
        for pattern in ("*.csv", "*.json"):
            yield from (BASE / "data").rglob(pattern)
    else:
        for figure in ("training_coverage", "reserve_skill"):
            yield BASE / "figures" / f"{figure}.pdf"
        for table in (BASE / "data/ngiab").glob("*.csv"):
            if root == "owp_report" or table.stem in {
                "sources",
                "signal_windows",
                "passes",
                "source_summary",
                "stations",
                "bootstrap",
                "holdout",
                "holdout_summary",
                "regimes",
            }:
                yield table


def kit(root):
    files = {str(p.relative_to(BASE)): p for p in manuscript_files(root)}
    files["data/ngiab/verify.py"] = VERIFY / "ngiab_result/verify.py"
    if root == "owp_report":
        for ext in ("pdf", "tex"):
            files[f"diagnostics.{ext}"] = BASE / f"build/diagnostics.{ext}"
        md = LOGS / "regional_training_report.md"
        prefix = "appendix/development_logs_and_review/"
        files[prefix + md.name] = md
        files[prefix + "verification/regional_report/render.py"] = (
            VERIFY / "regional_report/render.py"
        )
        for path in re.findall(r"!\[.*?\]\(([^)]+)\)", md.read_text()):
            files[prefix + path] = LOGS / path
    return files


def check_data():
    folder = BASE / "data/ngiab"
    for group in ("ngiab_result", "ngiab_handoff", "ngiab_terrain"):
        for path in (VERIFY / group).glob("*.csv"):
            if path.read_bytes() != (folder / path.name).read_bytes():
                raise ValueError(f"Manuscript data differ from {path}")
    registry = BASE.parent / "configs/ngiab_regional/stations.csv"
    if registry.read_bytes() != (folder / registry.name).read_bytes():
        raise ValueError("Station assignments differ from the reviewed registry")


def command(directory, *args):
    result = subprocess.run(
        args,
        check=False,
        cwd=directory,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if result.returncode:
        raise RuntimeError(result.stdout.decode(errors="replace"))
    return result.stdout


def package(root, target):
    files = kit(root)
    plot = "make_figures.py" if root == "main" else "plot_ngiab.py"
    guide = f"""NeuralNgen / {root.replace("_", " ")}
Select {root}.tex and pdfLaTeX with BibTeX. The local build command is
bash compile.sh {root}

The supplied figures suffice to build the document. To regenerate the
regional summaries and figures with Python, NumPy, pandas and Matplotlib
in this folder, run

python data/ngiab/verify.py --tables-only
python {plot}

Station IDs are eight-digit strings. The full verification mode requires
the NeuralNgen checkout and local run archives. The kit contains summary
tables and excludes model weights and hourly forcing archives.
"""
    if root == "owp_report":
        guide += """
For an optional edit of Appendix A, change regional_training_report.md in
appendix/development_logs_and_review. With ReportLab and DejaVu fonts run

python appendix/development_logs_and_review/verification/regional_report/render.py
cp appendix/manuscript/build/diagnostics.* .
bash compile.sh owp_report

Appendix Markdown links refer to the full repository.
"""
    reference = BASE / f"{root}.pdf"
    if root == "owp_report":
        reference = LOGS / "regional_training_report.pdf"
    with tempfile.TemporaryDirectory() as scratch:
        archive = Path(scratch) / target
        with ZipFile(archive, "w") as z:
            z.writestr(ZipInfo("README.txt"), guide, ZIP_DEFLATED)
            for name, path in sorted(files.items()):
                z.writestr(ZipInfo(name), path.read_bytes(), ZIP_DEFLATED)
        with ZipFile(archive) as z:
            z.extractall(scratch)
        if root == "owp_report":
            command(
                scratch,
                os.environ.get("REPORT_PYTHON", "/usr/bin/python3"),
                "appendix/development_logs_and_review/verification/regional_report/render.py",
            )
            for ext in ("tex", "pdf"):
                name = f"diagnostics.{ext}"
                restored = Path(scratch, "appendix/manuscript/build", name)
                if restored.read_bytes() != Path(scratch, name).read_bytes():
                    raise ValueError(f"Regenerated appendix differs from {name}")
        command(scratch, sys.executable, "data/ngiab/verify.py", "--tables-only")
        command(scratch, sys.executable, plot)
        command(scratch, "bash", "compile.sh", root)
        original = command(BASE, "pdftotext", "-layout", reference, "-")
        rebuilt = command(scratch, "pdftotext", "-layout", f"{root}.pdf", "-")
        if rebuilt != original:
            raise ValueError(f"Rebuilt PDF text differs from {reference}")
        (BASE / target).write_bytes(archive.read_bytes())
        print(f"{target} verified in isolation against {reference.name}")


if __name__ == "__main__":
    check_data()
    for name, dest in PAPERS.items():
        package(name, dest)
