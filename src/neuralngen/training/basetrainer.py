"""Train over aligned site batches or within-basin time chunks."""

import hashlib
import json
import random
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from neuralngen.dataset.batches import batches, predict_batch
from neuralngen.training.loss import ngenLoss
from neuralngen.utils.distance import compute_distance_matrix
from neuralngen.validate.epoch_validation import validate_epoch


def _weight_digest(path):
    """Identify the exact weights paired with a training state sidecar."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class BaseTrainer:
    def __init__(self, cfg, model, dataset_class):
        cfg.validate()
        self.cfg = cfg
        self.device = torch.device(cfg.device or "cpu")
        self.model = model.to(self.device)
        self.mode = getattr(cfg, "batch_mode", "spatial")
        self.persistent = getattr(cfg, "persistent_state", False)
        self.stride = getattr(cfg, "train_stride", cfg.batch_timesteps)
        self.criterion = ngenLoss(cfg)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.learning_rate)
        seed_all(cfg.seed)
        self.run_dir = (
            Path(cfg.output_dir)
            / f"{cfg.experiment_name}_{datetime.now():%Y%m%d-%H%M%S-%f}"
        )
        self.run_dir.mkdir(parents=True, exist_ok=False)
        saved = cfg.as_dict()
        for key, value in saved.items():
            if isinstance(value, Path):
                saved[key] = value.resolve()
        saved.update(
            batch_mode=self.mode,
            persistent_state=self.persistent,
            train_stride=self.stride,
            nse_reduction=self.criterion.reduction,
            validation_batch_mode=getattr(cfg, "validation_batch_mode", self.mode),
        )
        type(cfg)(saved).dump(self.run_dir / "config.yml")
        try:
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).parent,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            revision = None
        (self.run_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "revision": revision,
                    "torch": str(torch.__version__),
                    "seed": cfg.seed,
                }
            )
        )
        self.train_dataset = dataset_class(cfg, period="train", run_dir=self.run_dir)
        self.validation_dataset = dataset_class(
            cfg, period="validation", run_dir=self.run_dir
        )
        if not self.train_dataset:
            raise ValueError("No training data after warm-up")
        if not self.validation_dataset:
            raise ValueError("No validation data after warm-up")
        self.start_epoch = 1

    def train(self):
        cfg = self.cfg
        for epoch in range(self.start_epoch, cfg.epochs + 1):
            losses = []
            self._train_epoch(epoch, losses)
            if not losses:
                raise ValueError("No batches with usable training labels")
            print(
                f"Epoch {epoch} | {len(losses)} updates | mean loss {np.mean(losses):.6f}"
            )
            self._save_model(epoch)
            validate_epoch(
                self.model,
                cfg,
                device=self.device,
                dataset=self.validation_dataset,
                metrics_path=self.run_dir / f"validation_epoch{epoch:03d}.csv",
            )

    def _train_epoch(self, epoch, epoch_losses):
        """Run the shared calendar-aware batch scheduler."""
        cfg = self.cfg
        self.model.train()
        for _ in range(cfg.epoch_coverage_factor):
            states = {} if self.persistent else None
            stream = batches(
                self.train_dataset,
                self.mode,
                persistent=self.persistent,
                shuffle=True,
                stride=self.stride,
            )
            for batch in tqdm(stream, desc=f"Epoch {epoch}", leave=False):
                pred, y = predict_batch(self.model, batch, self.device, states)
                if not torch.isfinite(y).any():
                    continue
                data = {"y": y}
                if cfg.variogram_weight:
                    data["distance_matrix"] = compute_distance_matrix(
                        batch["x_info"], normalize=True
                    )
                loss, _ = self.criterion({"y_hat": pred}, data)
                if not loss.requires_grad:
                    continue
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    getattr(cfg, "clip_gradient_norm", float("inf")),
                    error_if_nonfinite=True,
                )
                self.optimizer.step()
                epoch_losses.append(loss.item())

    def _save_model(self, epoch):
        path = self.run_dir / f"model_epoch{epoch:03d}.pt"
        torch.save(self.model.state_dict(), path)
        alg, keys, pos, has_gauss, cached = np.random.get_state()
        torch.save(
            {
                "epoch": epoch,
                "weight_sha256": _weight_digest(path),
                "train_basins": list(self.train_dataset.basins),
                "optimizer": self.optimizer.state_dict(),
                "python": random.getstate(),
                "numpy": (alg, keys.tolist(), pos, has_gauss, cached),
                "cpu": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all()
                if self.device.type == "cuda"
                else [],
            },
            path.with_suffix(".state.pt"),
        )

    def resume(self, path):
        path = Path(path)
        old = type(self.cfg)(path.parent / "config.yml")
        current = type(self.cfg)(self.run_dir / "config.yml")
        for key in (
            "dataset",
            "forcings",
            "dynamic_inputs",
            "target_variables",
            "static_attributes",
            "hidden_size",
            "train_start_date",
            "train_end_date",
            "batch_mode",
            "batch_timesteps",
            "batch_sites",
            "train_stride",
            "persistent_state",
            "sequence_length",
            "learning_rate",
            "epoch_coverage_factor",
            "residual_loss",
            "residual_weight",
            "variogram_weight",
            "fdc_weight",
            "nse_reduction",
        ):
            if old[key] != current[key]:
                raise ValueError(f"Resume configuration mismatch for {key}")
        for key, default in (("dropout", 0.0), ("clip_gradient_norm", float("inf"))):
            if getattr(old, key, default) != getattr(current, key, default):
                raise ValueError(f"Resume configuration mismatch for {key}")
        for file in (self.run_dir / "scalers").glob("*.json"):
            if json.loads(file.read_text()) != json.loads(
                (path.parent / "scalers" / file.name).read_text()
            ):
                raise ValueError(f"Resume scaler mismatch for {file.name}")
        state = torch.load(
            path.with_suffix(".state.pt"), map_location="cpu", weights_only=True
        )
        # Preserve compatibility with earlier sidecars missing these fields.
        if "weight_sha256" in state and state["weight_sha256"] != _weight_digest(path):
            raise ValueError("Resume weights do not match their optimizer sidecar")
        if "train_basins" in state and state["train_basins"] != list(
            self.train_dataset.basins
        ):
            raise ValueError("Resume training basins or ordering changed")
        self.model.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)
        )
        self.optimizer.load_state_dict(state["optimizer"])
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["cpu"])
        if self.device.type == "cuda" and state["cuda"]:
            torch.cuda.set_rng_state_all(state["cuda"])
        self.start_epoch = state["epoch"] + 1
