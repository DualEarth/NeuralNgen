"""NextGen serialization protocol v0.2, private to the hourly catchment BMI.

The engine owns checkpoint storage and record indexing. A model payload
is a fixed-width little-endian header, two float32 LSTM state vectors and
a SHA-256 checksum. Decoding never executes code or allocates based on a
payload-supplied length.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from weakref import WeakKeyDictionary

import numpy as np
import torch

CREATE = "ngen::serialization_create"
FREE = "ngen::serialization_free"
SIZE = "ngen::serialization_size"
STATE = "ngen::serialization_state"
UNITS = {
    CREATE: "ngen::trigger",
    FREE: "ngen::trigger",
    SIZE: "bytes",
    STATE: "ngen::opaque",
}

# Format version, catchment and model identifier, elapsed seconds, inputs
# (precipitation, temperature) and outputs (runoff depth, discharge).
# NGL2 binds each capture to the next UTC hour. Manual configurations without
# a calendar retain the original NGL1 relative clock and identity.
_RELATIVE = b"NGL1"
_CALENDAR = b"NGL2"
_HEADER = struct.Struct("<4s32sq4d")
_CHECKSUM_BYTES = hashlib.sha256().digest_size
_DIGESTS = WeakKeyDictionary()


def model_digest(model) -> bytes:
    """Cache the immutable inference model's weights and scaler fingerprint."""
    if model not in _DIGESTS:
        _DIGESTS[model] = model.digest()
    return _DIGESTS[model]


class Checkpoint:
    """Allocate only when the host uses the NextGen serialization extension."""

    def __init__(self, model, basin_id, area, attributes, start_epoch):
        self.start_epoch = start_epoch
        self.magic = _RELATIVE if start_epoch is None else _CALENDAR
        self.area = area
        metadata = json.dumps(
            [basin_id, area, *attributes[0].tolist()], allow_nan=False
        )
        self.identity = hashlib.sha256(model_digest(model) + metadata.encode()).digest()
        self.length = _HEADER.size + 2 * model.hidden_size * 4 + _CHECKSUM_BYTES
        self.values = {
            CREATE: np.zeros(1, np.int32),
            FREE: np.zeros(1, np.int32),
            SIZE: np.zeros(1, np.int64),
            STATE: np.empty(0, np.uint8),
        }

    def _set_buffer(self, buffer):
        self.values[STATE] = buffer
        self.values[SIZE][0] = buffer.nbytes

    def _identity_at(self, local_seconds):
        if self.start_epoch is None:
            return self.identity
        next_utc = struct.pack("<q", self.start_epoch + local_seconds)
        return hashlib.sha256(self.identity + next_utc).digest()

    def _validate(self, elapsed, precip, temp, depth, discharge, vectors):
        if elapsed < 0 or elapsed % 3600 or elapsed > 2**53:
            raise ValueError("Invalid checkpoint clock")
        if (
            not np.isfinite(vectors).all()
            or not np.isfinite([depth, discharge]).all()
            or min(depth, discharge) < 0
            or not math.isclose(
                depth * 1000 * self.area / 3.6, discharge, rel_tol=1e-12, abs_tol=1e-12
            )
            or (not elapsed and (depth != 0 or discharge != 0 or vectors.any()))
        ):
            raise ValueError("Invalid checkpoint state")
        # Before the first update, the host may have set only one input.
        if not (
            math.isfinite(precip) and precip >= 0 or not elapsed and math.isnan(precip)
        ) or not (math.isfinite(temp) and temp > 0 or not elapsed and math.isnan(temp)):
            raise ValueError("Invalid checkpoint forcing")

    def capture(self, elapsed, local_seconds, forcing, depth, discharge, state):
        header = _HEADER.pack(
            self.magic,
            self._identity_at(local_seconds),
            elapsed,
            *forcing,
            depth,
            discharge,
        )
        if state is None:
            body = bytes(self.length - len(header) - _CHECKSUM_BYTES)
        else:
            body = b"".join(
                t.numpy().astype("<f4", copy=False).tobytes() for t in state
            )
        self._validate(elapsed, *forcing, depth, discharge, np.frombuffer(body, "<f4"))
        payload = header + body
        self._set_buffer(
            np.frombuffer(payload + hashlib.sha256(payload).digest(), np.uint8).copy()
        )

    def free(self):
        self._set_buffer(np.empty(0, np.uint8))

    def prepare(self, size):
        # Bmi_Py_Adapter uses GetVarNbytes(STATE) to size the next SetValue.
        if size.shape != (1,) or size.dtype.kind not in "iu" or size[0] != self.length:
            raise ValueError(f"Expected a {self.length}-byte LSTM checkpoint")
        self._set_buffer(np.zeros(self.length, np.uint8))

    def decode(self, src):
        if (
            self.values[STATE].size != self.length
            or src.shape != (self.length,)
            or src.dtype != np.uint8
        ):
            raise ValueError("Unexpected checkpoint size or dtype")
        raw = src.tobytes()
        payload = raw[:-_CHECKSUM_BYTES]
        if hashlib.sha256(payload).digest() != raw[-_CHECKSUM_BYTES:]:
            raise ValueError("Checkpoint checksum mismatch")
        magic, identity, elapsed, precip, temp, depth, discharge = _HEADER.unpack_from(
            payload
        )
        if magic != self.magic or self._identity_at(0) != identity:
            raise ValueError(
                "Incompatible checkpoint version, catchment, attributes, model or next UTC hour"
            )
        vectors = np.frombuffer(payload, dtype="<f4", offset=_HEADER.size)
        self._validate(elapsed, precip, temp, depth, discharge, vectors)
        state = None
        if elapsed:
            state = (
                torch.from_numpy(vectors.astype(np.float32))
                .reshape(2, 1, 1, -1)
                .unbind(0)
            )
        np.copyto(self.values[STATE], src)
        return elapsed, (precip, temp), depth, discharge, state
