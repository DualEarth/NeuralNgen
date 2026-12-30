"""Package only the report, model files, verification examples and shareable tables."""

import hashlib
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
MODEL = HERE / "model"
PREFIX = "OWP_NeuralNgen_v2"
RUN = HERE.parent / "runs/ngiab_regional_v2/epoch-003"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package():
    model_files = [
        "model_epoch003.pt",
        "config.yml",
        "train_data/train_data_scaler.yml",
        "README.md",
        "example_bmi.yml",
        "example_bmi_high.yml",
        "check_bmi.py",
        "transfer_check.csv",
        "example_hoh.yml",
        "hoh_hourly.csv.gz",
    ]
    tables = [
        "stations.csv",
        "hydrographs.csv",
        "gauge_scores.csv",
        "catchment_maps.csv",
        "interface_checks.csv",
    ]
    for key in ("model_epoch003.pt", "train_data/train_data_scaler.yml"):
        if sha(RUN / key) != sha(MODEL / key):
            raise ValueError(f"File differs from the selected model: {key}")
    sums = "".join(f"{sha(MODEL / name)}  {name}\n" for name in sorted(model_files))
    (MODEL / "SHA256SUMS").write_text(sums)
    share = [HERE / "OWP_progress_report.pdf", HERE / "README.md", MODEL / "SHA256SUMS"]
    share += [MODEL / name for name in model_files]
    share += [HERE / "results" / name for name in tables]
    with TemporaryDirectory(dir=HERE) as work:
        archive = Path(work) / f"{PREFIX}.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for path in share:
                if path.is_symlink() or not path.stat().st_size:
                    raise ValueError(path)
                if path.suffix in {".md", ".py", ".yml", ".csv"}:
                    text = path.read_text()
                    if any(
                        marker in text for marker in ("/home/", "/data/ngen", "/tmp/")
                    ):
                        raise ValueError(f"Host path in {path}")
                z.write(path, Path(PREFIX) / path.relative_to(HERE))
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None and len(z.namelist()) == len(share)
        archive.replace(HERE / archive.name)


if __name__ == "__main__":
    package()
