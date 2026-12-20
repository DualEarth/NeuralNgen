# src/neuralngen/dataset/__init__.py

from neuralngen.dataset.basedataset import BaseDataset
from neuralngen.dataset.camelsus import CamelsUS
from neuralngen.dataset.collate import custom_collate
from neuralngen.dataset.dailycamelsus import DailyCamelsDataset
from neuralngen.dataset.hourlycamelsus import HourlyCamelsDataset

__all__ = [
    "BaseDataset",
    "CamelsUS",
    "DailyCamelsDataset",
    "HourlyCamelsDataset",
    "custom_collate",
    "dataset_class",
]


def dataset_class(cfg):
    classes = {
        "hourly_camels_us": HourlyCamelsDataset,
        "daily_camels_us": DailyCamelsDataset,
    }
    if cfg.dataset not in classes:
        raise ValueError(f"Unknown dataset {cfg.dataset}")
    return classes[cfg.dataset]
