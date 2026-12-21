# src/neuralngen/training/persistent_trainer.py

from __future__ import annotations

import math
import random

from neuralngen.training.basetrainer import BaseTrainer


class BasinChronoInterleaveSampler:
    """
    Yields batches that are chronological within each basin,
    but randomly interleaved across basins.
    """

    def __init__(
        self,
        basin_to_sorted_pairs: dict[str, list[tuple]],
        batch_size: int,
        seed: int = 0,
    ):
        if batch_size < 1:
            raise ValueError("Expected positive batch size")
        self.basin_to_sorted_pairs = basin_to_sorted_pairs
        self.batch_size = batch_size
        self.seed = seed
        self._epoch = 0

        self._basin_num_batches = {}
        for basin_id, pairs in self.basin_to_sorted_pairs.items():
            self._basin_num_batches[basin_id] = math.ceil(len(pairs) / self.batch_size)

    def set_epoch(self, epoch: int):
        self._epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)

        ptr = {b: 0 for b in self._basin_num_batches}
        active = [b for b, nb in self._basin_num_batches.items() if nb > 0]

        while active:
            basin_id = rng.choice(active)
            k = ptr[basin_id]
            start = k * self.batch_size
            end = start + self.batch_size

            pairs = self.basin_to_sorted_pairs[basin_id]
            batch_pairs = pairs[start:end]

            yield basin_id, batch_pairs

            ptr[basin_id] += 1
            if ptr[basin_id] >= self._basin_num_batches[basin_id]:
                active.remove(basin_id)

    def __len__(self):
        return sum(self._basin_num_batches.values())


class PersistentTrainer(BaseTrainer):
    """Compatibility entry point using the shared gap-aware state cache.

    Chronologically interleaving independent windows by concatenating them
    would repeat warm-up samples and carry states over data gaps. The shared
    scheduler respects both basin/time modes and the state's tensor layout.
    """

    def __init__(self, cfg, model, dataset_class):
        from neuralngen.utils import Config

        effective = Config({**cfg.as_dict(), "persistent_state": True})
        super().__init__(effective, model, dataset_class)
