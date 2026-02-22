from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


PATIENT_SHAPE = (128, 128, 128)
OAR_ROIS = (
    "Brainstem",
    "SpinalCord",
    "RightParotid",
    "LeftParotid",
    "Esophagus",
    "Larynx",
    "Mandible",
)
TARGET_ROIS = ("PTV56", "PTV63", "PTV70")
ALL_ROIS = OAR_ROIS + TARGET_ROIS

SPLIT_ALIASES = {
    "train": ("train-pats",),
    "train-pats": ("train-pats",),
    "val": ("validation-pats", "valid-pats"),
    "valid": ("validation-pats", "valid-pats"),
    "valid-pats": ("valid-pats", "validation-pats"),
    "validation-pats": ("validation-pats", "valid-pats"),
    "test": ("test-pats",),
    "test-pats": ("test-pats",),
}
SPLIT_DIR_NAMES = ("train-pats", "validation-pats", "valid-pats", "test-pats")
DATA_ROOT_DIR_ALIASES = ("provided_data", "provided-data")


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def patient_id_to_int(patient_id: str) -> int:
    # Accept ids such as "pt_1" and safely fall back for unexpected names.
    try:
        return int(patient_id.split("pt_")[-1])
    except ValueError:
        return 10**9


def sort_patient_dirs(patient_dirs: Iterable[Path]) -> list[Path]:
    return sorted(patient_dirs, key=lambda p: patient_id_to_int(p.name))


def list_patient_dirs(split_dir: str | Path) -> list[Path]:
    split_path = Path(split_dir)
    if not split_path.exists():
        return []
    return sort_patient_dirs([p for p in split_path.iterdir() if p.is_dir() and p.name.startswith("pt_")])


def _contains_split_dirs(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    return any((path / split_name).exists() for split_name in SPLIT_DIR_NAMES)


def resolve_data_root(data_root: str | Path) -> Path:
    root = Path(data_root)
    search_candidates = [root]
    search_candidates.extend(root / alias for alias in DATA_ROOT_DIR_ALIASES)

    # Deduplicate while preserving order.
    seen: set[Path] = set()
    ordered_candidates: list[Path] = []
    for candidate in search_candidates:
        if candidate not in seen:
            seen.add(candidate)
            ordered_candidates.append(candidate)

    for candidate in ordered_candidates:
        if _contains_split_dirs(candidate):
            return candidate

    tried = ", ".join(str(c) for c in ordered_candidates)
    raise FileNotFoundError(
        "Could not resolve dataset root with split folders. "
        f"Tried: {tried}"
    )


def infer_default_data_root(reference_file: str | Path) -> Path:
    # reference_file is typically .../data/training/<script>.py
    reference_path = Path(reference_file).resolve()
    training_dir = reference_path.parent
    data_dir = training_dir.parent

    candidates = [
        data_dir / "provided_data",
        data_dir / "provided-data",
        data_dir,
    ]

    for candidate in candidates:
        if _contains_split_dirs(candidate):
            return candidate

    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "Could not infer default OpenKBP data root from training directory. "
        f"Tried: {tried}"
    )


def resolve_split_dir(data_root: str | Path, split: str) -> Path:
    root = resolve_data_root(data_root)

    candidates = SPLIT_ALIASES.get(split, (split,))
    for candidate in candidates:
        candidate_path = root / candidate
        if candidate_path.exists():
            return candidate_path

    tried = ", ".join(str(root / c) for c in candidates)
    raise FileNotFoundError(f"Could not resolve split '{split}'. Tried: {tried}")


def load_sparse_csv(csv_path: str | Path) -> dict[str, np.ndarray | None]:
    csv_path = Path(csv_path)

    if csv_path.name == "voxel_dimensions.csv":
        values = np.loadtxt(csv_path, dtype=np.float32)
        return {"indices": None, "data": np.asarray(values, dtype=np.float32)}

    df = pd.read_csv(csv_path, index_col=0)
    indices = df.index.to_numpy(dtype=np.int64)

    data: np.ndarray | None
    if "data" in df.columns and not df["data"].isna().all():
        data = df["data"].to_numpy(dtype=np.float32)
    else:
        data = None

    return {"indices": indices, "data": data}


def sparse_to_dense(
    shape: Sequence[int],
    indices: np.ndarray,
    data: np.ndarray | None = None,
    fill_value: float = 1.0,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    dense = np.zeros(int(np.prod(shape)), dtype=dtype)
    if indices.size == 0:
        return dense.reshape(shape)

    flat_indices = indices.astype(np.int64, copy=False)
    if data is None:
        dense[flat_indices] = fill_value
    else:
        dense[flat_indices] = data.astype(dtype, copy=False)

    return dense.reshape(shape)


def dense_to_sparse(
    dense: np.ndarray,
    threshold: float = 0.0,
    nonzero_only: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(dense)
    flat = x.reshape(-1)

    if nonzero_only:
        if threshold <= 0:
            keep = flat != 0
        else:
            keep = flat > threshold
    else:
        keep = np.ones_like(flat, dtype=bool)

    indices = np.nonzero(keep)[0].astype(np.int64)
    data = flat[keep].astype(np.float32)
    return indices, data


def save_sparse_csv(
    csv_path: str | Path,
    indices: np.ndarray,
    data: np.ndarray | None,
) -> None:
    csv_path = Path(csv_path)
    ensure_dir(csv_path.parent)

    if data is None:
        # Useful for storing binary masks in the same sparse format.
        out_df = pd.DataFrame(index=indices.astype(np.int64), data={"data": np.nan})
    else:
        out_df = pd.DataFrame(index=indices.astype(np.int64), data={"data": data.astype(np.float32)})
    out_df.to_csv(csv_path)


def voxel_volume_mm3(voxel_dimensions: np.ndarray) -> float:
    return float(np.prod(np.asarray(voxel_dimensions, dtype=np.float32)))


def build_tradeoff_weights(alpha: float) -> np.ndarray:
    # alpha=1.0 means pure target emphasis, alpha=0.0 means pure OAR emphasis.
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return np.asarray([alpha, 1.0 - alpha], dtype=np.float32)
