from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .general_functions import (
    ALL_ROIS,
    PATIENT_SHAPE,
    build_tradeoff_weights,
    infer_default_data_root,
    list_patient_dirs,
    load_sparse_csv,
    resolve_split_dir,
    sparse_to_dense,
)


@dataclass
class OpenKBPDataConfig:
    split: str
    data_root: str | Path | None = None
    patient_shape: tuple[int, int, int] = PATIENT_SHAPE
    include_dose: bool = True
    cache_in_memory: bool = False
    ct_window: tuple[float, float] = (0.0, 4095.0)
    random_tradeoff: bool = False
    fixed_tradeoff_alpha: float = 0.5


class OpenKBPDataset(Dataset):
    """PyTorch Dataset for OpenKBP sparse CSV patient folders."""

    def __init__(self, config: OpenKBPDataConfig):
        self.config = config
        self.patient_shape = config.patient_shape
        self.include_dose = config.include_dose
        self.cache_in_memory = config.cache_in_memory
        self.ct_window = config.ct_window
        self.random_tradeoff = config.random_tradeoff
        self.fixed_tradeoff_alpha = config.fixed_tradeoff_alpha

        self.rois = ALL_ROIS

        if config.data_root is None:
            data_root = infer_default_data_root(__file__)
        else:
            data_root = config.data_root

        split_dir = resolve_split_dir(data_root, config.split)
        self.data_root = split_dir.parent
        self.split_dir = split_dir
        self.patient_dirs = list_patient_dirs(split_dir)
        if not self.patient_dirs:
            raise FileNotFoundError(f"No patient folders found in {split_dir}")

        self._cache: dict[int, dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self.patient_dirs)

    def _normalize_ct(self, ct: np.ndarray) -> np.ndarray:
        low, high = self.ct_window
        ct = np.clip(ct, low, high)
        denom = max(high - low, 1.0)
        ct = (ct - low) / denom
        return ct.astype(np.float32)

    def _sample_tradeoff(self) -> np.ndarray:
        if self.random_tradeoff:
            # Sample different target-vs-OAR emphases for multi-plan generation.
            alpha = float(np.random.uniform(0.05, 0.95))
        else:
            alpha = self.fixed_tradeoff_alpha
        return build_tradeoff_weights(alpha)

    def _load_patient(self, patient_dir: Path) -> dict[str, Any]:
        shape = self.patient_shape

        ct_info = load_sparse_csv(patient_dir / "ct.csv")
        ct = sparse_to_dense(shape, ct_info["indices"], ct_info["data"], dtype=np.float32)
        ct = self._normalize_ct(ct)

        possible_info = load_sparse_csv(patient_dir / "possible_dose_mask.csv")
        possible_dose_mask = sparse_to_dense(
            shape,
            possible_info["indices"],
            data=None,
            fill_value=1.0,
            dtype=np.float32,
        )

        voxel_dims = load_sparse_csv(patient_dir / "voxel_dimensions.csv")["data"].astype(np.float32)

        structure_masks = np.zeros((len(self.rois), *shape), dtype=np.float32)
        for roi_idx, roi_name in enumerate(self.rois):
            roi_path = patient_dir / f"{roi_name}.csv"
            if roi_path.exists():
                roi_info = load_sparse_csv(roi_path)
                structure_masks[roi_idx] = sparse_to_dense(
                    shape,
                    roi_info["indices"],
                    data=None,
                    fill_value=1.0,
                    dtype=np.float32,
                )

        dose = None
        dose_path = patient_dir / "dose.csv"
        if self.include_dose and dose_path.exists():
            dose_info = load_sparse_csv(dose_path)
            dose = sparse_to_dense(shape, dose_info["indices"], dose_info["data"], dtype=np.float32)

        return {
            "patient_id": patient_dir.name,
            "ct": ct[None, ...],
            "structure_masks": structure_masks,
            "possible_dose_mask": possible_dose_mask[None, ...],
            "voxel_dimensions": voxel_dims,
            "dose": None if dose is None else dose[None, ...],
            "tradeoff_weights": self._sample_tradeoff(),
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.cache_in_memory and index in self._cache:
            cached = self._cache[index]
            patient = {
                key: (value.copy() if isinstance(value, np.ndarray) else value)
                for key, value in cached.items()
            }
        else:
            patient_dir = self.patient_dirs[index]
            patient = self._load_patient(patient_dir)
            if self.cache_in_memory:
                self._cache[index] = {
                    key: (value.copy() if isinstance(value, np.ndarray) else value)
                    for key, value in patient.items()
                }

        sample: dict[str, Any] = {
            "patient_id": patient["patient_id"],
            "ct": torch.from_numpy(patient["ct"]).float(),
            "structure_masks": torch.from_numpy(patient["structure_masks"]).float(),
            "possible_dose_mask": torch.from_numpy(patient["possible_dose_mask"]).float(),
            "voxel_dimensions": torch.from_numpy(patient["voxel_dimensions"]).float(),
            "tradeoff_weights": torch.from_numpy(patient["tradeoff_weights"]).float(),
        }

        if patient["dose"] is not None:
            sample["dose"] = torch.from_numpy(patient["dose"]).float()

        return sample


def make_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    pin_memory: bool = True,
    drop_last: bool = False,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )


def build_train_val_dataloaders(
    data_root: str | Path | None = None,
    batch_size: int = 1,
    num_workers: int = 0,
    pin_memory: bool = True,
    cache_in_memory: bool = False,
    random_tradeoff_train: bool = True,
) -> tuple[DataLoader, DataLoader]:
    train_cfg = OpenKBPDataConfig(
        data_root=data_root,
        split="train",
        include_dose=True,
        cache_in_memory=cache_in_memory,
        random_tradeoff=random_tradeoff_train,
    )
    val_cfg = OpenKBPDataConfig(
        data_root=data_root,
        split="val",
        include_dose=True,
        cache_in_memory=cache_in_memory,
        random_tradeoff=False,
        fixed_tradeoff_alpha=0.5,
    )

    train_ds = OpenKBPDataset(train_cfg)
    val_ds = OpenKBPDataset(val_cfg)

    train_loader = make_dataloader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = make_dataloader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return train_loader, val_loader

