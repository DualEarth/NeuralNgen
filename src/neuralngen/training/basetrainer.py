"""Train over aligned site batches or within-basin time chunks."""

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
            self.model.train()
            losses = []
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
                    losses.append(loss.item())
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
        """Run one training epoch. Override in subclasses for different strategies."""
        all_pairs = self.train_dataset.samples.copy()
        random.shuffle(all_pairs)

        batch_size = self.cfg.batch_sites
        batches = [all_pairs[i:i + batch_size] for i in range(0, len(all_pairs), batch_size)]

        pbar = tqdm(batches, desc=f"Epoch {epoch}")
        for batch_pairs in pbar:
            batch_samples = [
                self.train_dataset._load_window(basin, start_idx)
                for basin, start_idx in batch_pairs
            ]
            batch = custom_collate(batch_samples)

            x_d = batch["x_d"].to(self.device)
            x_s = batch["x_s"].to(self.device)
            y = batch["y"].to(self.device)

            distance_matrix = compute_distance_matrix(batch["x_info"], normalize=True)

            preds = self.model(x_d, x_s)
            seq_len = self.cfg.sequence_length
            y_hat = preds["y_hat"][..., seq_len:, :]
            y_true = y[..., seq_len:, :]

            loss, loss_components = self.criterion(
                prediction={"y_hat": y_hat},
                data={"y": y_true, "distance_matrix": distance_matrix},
            )

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            epoch_losses.append(loss.item())
            pbar.set_postfix({"loss": loss.item()})

    def _save_model(self, epoch):
        path = self.run_dir / f"model_epoch{epoch:03d}.pt"
        torch.save(self.model.state_dict(), path)
        alg, keys, pos, has_gauss, cached = np.random.get_state()
        torch.save(
            {
                "epoch": epoch,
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
        ):
            if old[key] != current[key]:
                raise ValueError(f"Resume configuration mismatch for {key}")
        for file in (self.run_dir / "scalers").glob("*.json"):
            if json.loads(file.read_text()) != json.loads(
                (path.parent / "scalers" / file.name).read_text()
            ):
                raise ValueError(f"Resume scaler mismatch for {file.name}")
        state = torch.load(
            path.with_suffix(".state.pt"), map_location="cpu", weights_only=True
        )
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
