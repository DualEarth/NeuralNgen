"""Trainable hourly catchment model and NOAA-OWP LSTM deployment bundles.

A model evaluates many independent catchments in parallel. A single row and
one time step reproduce the OWP BMI update. The caller owns recurrent states
and converts each local depth to a lateral flux using its incremental area.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from ruamel.yaml import YAML
from torch import Tensor, nn

from neuralngen.models import NgenLSTM

DYNAMIC_INPUTS = ("APCP_surface", "TMP_2maboveground")  # mm/h, K
STATIC_ATTRIBUTES = ("elev_mean", "slope_mean")  # m, m/km
TARGET = "QObs(mm/h)"
# The reference bmi_lstm.scale_outputs recognizes these equivalent hourly
# depth names. Publish one canonical spelling regardless of the source.
_HOURLY_TARGETS = (TARGET, "QObs(mm/hr)", "qobs_mm_per_hour")
_SCALER_PATH = Path("train_data/train_data_scaler.yml")
_HEAD_KEYS = {"head.weight": "head.net.0.weight", "head.bias": "head.net.0.bias"}


def _positive_int(value: int, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _read_yaml(path: Path) -> dict:
    data = YAML(typ="safe").load(path)
    if not isinstance(data, dict):
        raise TypeError(f"Expected a YAML mapping in {path}")
    return data


def _scale_values(data: dict, feature_key: str, attribute_key: str, target: str):
    """Read by name in model order even when the YAML mapping is sorted."""
    dynamic = data[feature_key]["data_vars"]
    static = data[attribute_key]
    inputs = [dynamic[k]["data"] for k in DYNAMIC_INPUTS]
    inputs.extend(static[k] for k in STATIC_ATTRIBUTES)
    output = dynamic[target]["data"]
    if any(type(v) not in (int, float) for v in (*inputs, output)):
        raise ValueError(
            f"Expected numeric scalar moments in {feature_key} and {attribute_key}"
        )
    return inputs, output


def _feature_scalers(features: list[float], target: float) -> dict:
    scalars = dict(zip(DYNAMIC_INPUTS, features))
    scalars[TARGET] = target
    return {
        "coords": {},
        "attrs": {},
        "dims": {},
        "data_vars": {
            key: {"dims": [], "attrs": {}, "data": value}
            for key, value in scalars.items()
        },
    }


def _validate_weights(weights: dict, hidden: int) -> None:
    shapes = {
        "lstm.weight_ih_l0": (4 * hidden, 4),
        "lstm.weight_hh_l0": (4 * hidden, hidden),
        "lstm.bias_ih_l0": (4 * hidden,),
        "lstm.bias_hh_l0": (4 * hidden,),
        "head.net.0.weight": (1, hidden),
        "head.net.0.bias": (1,),
    }
    if not isinstance(weights, dict) or weights.keys() != shapes.keys():
        raise ValueError("Expected a single-layer NeuralHydrology CudaLSTM state dict")
    for name, shape in shapes.items():
        tensor = weights[name]
        if (
            not isinstance(tensor, Tensor)
            or tensor.shape != shape
            or not tensor.is_floating_point()
            or not torch.isfinite(tensor.float()).all()
        ):
            raise ValueError(f"Expected finite OWP weights {name} with shape {shape}")


class OWPLSTM(nn.Module):
    """Apply the shared OWP hourly network to raw physical data.

    The four input moments are ordered as DYNAMIC_INPUTS followed by
    STATIC_ATTRIBUTES. The target moments refer to hourly depth in mm.
    Fit all moments on training data only. The serialized model includes
    its scalers so inference never needs observations.
    """

    def __init__(
        self,
        input_mean,
        input_std,
        output_mean,
        output_std,
        hidden_size: int = 126,
    ):
        super().__init__()
        self.hidden_size = _positive_int(hidden_size, "hidden_size")
        self.earliest_test_utc: str | None = None
        self.fit_signature: str | None = None
        self.source_epoch: int | None = None
        self.source_files: tuple[Path, ...] = ()
        for name, value in (
            ("input_mean", input_mean),
            ("input_std", input_std),
            ("output_mean", output_mean),
            ("output_std", output_std),
        ):
            # OWP reads scaler values in double precision before its fp32 LSTM.
            stat = torch.as_tensor(value, dtype=torch.float64, device="cpu")
            self.register_buffer(name, stat.detach().clone())

        self._validate_scalers()
        self.network = NgenLSTM(
            dynamic_input_size=len(DYNAMIC_INPUTS),
            static_input_size=len(STATIC_ATTRIBUTES),
            hidden_size=self.hidden_size,
            initial_forget_bias=3.0,
            dropout=0.1,
        ).float()  # The exported OWP network always uses fp32 parameters.

    def digest(self) -> bytes:
        """Identify the actual weights and scalers independent of their paths.

        Keep the little-endian tensor encoding stable across BMI restarts.
        Training mutates these tensors, so only frozen inference hosts may
        cache the result.
        """
        digest = hashlib.sha256()
        for name, tensor in sorted(self.state_dict().items()):
            a = tensor.cpu().numpy()
            digest.update(f"{name}:{a.shape}:{a.dtype.name}".encode())
            digest.update(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes())
        return digest.digest()

    def selection_digest(self, metadata: dict) -> str:
        """Detect accidental mixing of local selection records and OWP bundles."""
        record = json.dumps(metadata, sort_keys=True, allow_nan=False).encode()
        return hashlib.sha256(self.digest() + record).hexdigest()

    def _validate_scalers(self):
        # State dictionaries can replace buffers after construction. Validate
        # again before publishing the three-file deployment artifact.
        for name, stat in self.named_buffers(recurse=False):
            shape = (4,) if name.startswith("input") else ()
            if stat.shape != shape or not torch.isfinite(stat).all():
                raise ValueError(f"Expected finite {name} with shape {shape}")
            if name.endswith("_std") and not (stat > 0).all():
                raise ValueError(f"{name} must be positive")

    def signed_runoff(
        self,
        forcing: Tensor,
        attributes: Tensor,
        state: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Return the linear head in mm/h before the deployment clamp.

        The pilot's initialization can fit this signed output directly.
        Routed training and deployment use the nonnegative output of forward().
        """
        if forcing.ndim != 3 or forcing.shape[-1] != 2 or forcing.numel() == 0:
            raise ValueError("Expected forcing [catchment, hour, 2]")
        if attributes.shape != (forcing.shape[0], 2):
            raise ValueError("Expected attributes [catchment, 2] in forcing row order")
        if state is not None:
            shape = (1, forcing.shape[0], self.hidden_size)
            if len(state) != 2 or any(x.shape != shape for x in state):
                raise ValueError(f"Expected (hidden, cell) with shapes {shape}")
        dtype = self.network.lstm.weight_ih_l0.dtype
        x = (forcing - self.input_mean[:2]) / self.input_std[:2]
        s = (attributes - self.input_mean[2:]) / self.input_std[2:]
        out = self.network(x.to(dtype), s.to(dtype), state)
        runoff = out["y_hat"].squeeze(-1) * self.output_std + self.output_mean
        next_state = (out["h_n"].transpose(0, 1), out["c_n"].transpose(0, 1))
        return runoff, next_state

    def forward(
        self,
        forcing: Tensor,
        attributes: Tensor,
        state: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Return runoff [catchment, hour] in mm/h and (hidden, cell).

        Both state tensors have shape [1, catchment, hidden_size]. Pass the
        returned tuple into the next contiguous chunk of the same sites.
        Detachment between optimizer steps belongs to the training loop.
        """
        runoff, state = self.signed_runoff(forcing, attributes, state)
        return runoff.clamp_min(0), state

    @classmethod
    def from_owp(cls, config_path: str | Path) -> OWPLSTM:
        """Load the hourly NOAA-OWP example layout in evaluation mode.

        Resolve files against the config's own directory. This makes copied
        bundles independent of the original installation's run_dir and CWD.
        Call train() explicitly before fitting.
        """
        path = Path(config_path).absolute()
        cfg = _read_yaml(path)
        for key, expected in (
            ("dynamic_inputs", list(DYNAMIC_INPUTS)),
            ("static_attributes", list(STATIC_ATTRIBUTES)),
            ("model", "cudalstm"),
            ("head", "regression"),
            ("output_activation", "linear"),
        ):
            if cfg.get(key) != expected:
                raise ValueError(f"Unsupported {key} in {path}, expected {expected}")
        targets = cfg.get("target_variables")
        if (
            not isinstance(targets, list)
            or len(targets) != 1
            or targets[0] not in _HOURLY_TARGETS
        ):
            raise ValueError(
                f"Unsupported target_variables in {path}, expected one hourly runoff depth"
            )
        hidden = _positive_int(cfg.get("hidden_size"), "hidden_size")
        epoch = _positive_int(cfg.get("epochs"), "epochs")
        scaler_path = path.parent / _SCALER_PATH
        weights_path = path.parent / f"model_epoch{epoch:03d}.pt"
        data = _read_yaml(scaler_path)
        try:
            means, baseline = _scale_values(
                data, "xarray_feature_center", "attribute_means", targets[0]
            )
            scales, spread = _scale_values(
                data, "xarray_feature_scale", "attribute_stds", targets[0]
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Malformed OWP scaler in {path.parent}") from exc
        weights = torch.load(weights_path, map_location="cpu", weights_only=True)
        _validate_weights(weights, hidden)
        # Loading an inference model alongside a trainer should not change
        # its next CPU dropout mask or its next seeded initialization.
        with torch.random.fork_rng(devices=[]):
            model = cls(means, scales, baseline, spread, hidden)
        for key, old in _HEAD_KEYS.items():
            weights[key] = weights.pop(old)
        model.network.load_state_dict(weights, strict=True)
        model.source_files = (path, scaler_path, weights_path)
        model.source_epoch = epoch
        # The reference OWP layout has no selection record. Older local fits
        # record the time cutoff but predate the model/metadata consistency check.
        record = path.parent / "selection.json"
        if record.exists():
            metadata = json.loads(record.read_text(encoding="utf8"))
            if not isinstance(metadata, dict):
                raise ValueError(f"Invalid selection record in {record}")
            if "selection_sha256" in metadata:
                expected = metadata.pop("selection_sha256")
                if (
                    metadata.get("epoch") != epoch
                    or model.selection_digest(metadata) != expected
                ):
                    raise ValueError(
                        f"Saved selection disagrees with model or metadata in {path.parent}"
                    )
            cutoff = metadata.get("earliest_test_utc")
            if not isinstance(cutoff, str) or not cutoff:
                raise ValueError(f"Invalid test cutoff in {record}")
            model.earliest_test_utc = cutoff
            model.fit_signature = metadata.get("fit_signature")
        return model.eval()

    def export_owp(self, run_dir: str | Path, epoch: int = 1) -> Path:
        """Write an inference bundle to a new or empty directory.

        Returns the config.yml path for train_cfg_file in lstm.bmi_lstm.
        The upstream implementation opens run_dir relative to its process,
        so we emit an absolute path to the final folder.
        """
        epoch = _positive_int(epoch, "epoch")
        self._validate_scalers()
        target = Path(run_dir).resolve()
        if target.exists() and (not target.is_dir() or any(target.iterdir())):
            raise FileExistsError(f"Refusing to replace an existing bundle in {target}")
        weights = {
            _HEAD_KEYS.get(key, key): tensor.detach().cpu().float()
            for key, tensor in self.network.state_dict().items()
        }
        _validate_weights(weights, self.hidden_size)
        config = {
            "run_dir": str(target),
            "model": "cudalstm",
            "head": "regression",
            "output_activation": "linear",
            "hidden_size": self.hidden_size,
            "dynamic_inputs": list(DYNAMIC_INPUTS),
            "static_attributes": list(STATIC_ATTRIBUTES),
            "target_variables": [TARGET],
            "epochs": epoch,
        }
        means = self.input_mean.tolist()
        scales = self.input_std.tolist()
        scaler = {
            "xarray_feature_center": _feature_scalers(
                means[:2], self.output_mean.item()
            ),
            "xarray_feature_scale": _feature_scalers(
                scales[:2], self.output_std.item()
            ),
            "attribute_means": dict(zip(STATIC_ATTRIBUTES, means[2:])),
            "attribute_stds": dict(zip(STATIC_ATTRIBUTES, scales[2:])),
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            staging = Path(tmp)
            (staging / _SCALER_PATH).parent.mkdir()
            # The reference BMI uses PyYAML's YAML 1.1 scalar resolver.
            # Its safe loader treats a bare 1e-05 as text. This emitter uses
            # 1.0e-05 so even very small dry-site moments remain numbers.
            yaml = YAML(typ="safe", pure=True)
            yaml.version = (1, 1)
            yaml.default_flow_style = False
            yaml.dump(config, staging / "config.yml")
            yaml.dump(scaler, staging / _SCALER_PATH)
            torch.save(weights, staging / f"model_epoch{epoch:03d}.pt")
            staging.rename(target)
        return target / "config.yml"
