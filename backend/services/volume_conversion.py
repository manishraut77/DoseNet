from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

try:
    import nibabel as nib
except ImportError:  # pragma: no cover - exercised when dependency is missing.
    nib = None


DEFAULT_SHAPE = (128, 128, 128)
DEFAULT_SPACING_MM = (1.0, 1.0, 1.0)


def _coerce_shape(shape: Sequence[int]) -> tuple[int, int, int]:
    if len(shape) != 3:
        raise ValueError(f"Expected shape with 3 dimensions, received: {shape}")
    sx, sy, sz = (int(shape[0]), int(shape[1]), int(shape[2]))
    if sx <= 0 or sy <= 0 or sz <= 0:
        raise ValueError(f"Shape values must be positive. Received: {shape}")
    return sx, sy, sz


def _coerce_spacing(spacing: Sequence[float]) -> tuple[float, float, float]:
    if len(spacing) != 3:
        raise ValueError(f"Expected spacing with 3 values, received: {spacing}")
    sx, sy, sz = (float(spacing[0]), float(spacing[1]), float(spacing[2]))
    if sx == 0 or sy == 0 or sz == 0:
        raise ValueError(f"Spacing values must be non-zero. Received: {spacing}")
    return abs(sx), abs(sy), abs(sz)


def _decode_csv_bytes(csv_bytes: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return csv_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode CSV bytes with utf-8/utf-8-sig/latin-1.")


def _read_sparse_csv(csv_text: str) -> pd.DataFrame:
    lines = [line for line in str(csv_text).splitlines() if line.strip()]
    if not lines:
        return pd.DataFrame()
    header = 0 if any(ch.isalpha() for ch in lines[0]) else None
    return pd.read_csv(StringIO("\n".join(lines)), header=header)


def _to_numeric_array(series: pd.Series, *, default_value: float = np.nan) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    if np.isnan(default_value):
        return values
    invalid = ~np.isfinite(values)
    if np.any(invalid):
        values[invalid] = float(default_value)
    return values


def _value_column(df: pd.DataFrame) -> object | None:
    lower_to_col = {str(col).strip().lower(): col for col in df.columns}
    for candidate in ("value", "data", "dose", "intensity"):
        if candidate in lower_to_col:
            return lower_to_col[candidate]
    if df.shape[1] >= 4:
        return df.columns[3]
    if df.shape[1] >= 2:
        return df.columns[1]
    return None


def _parse_xyz_from_columns(df: pd.DataFrame, fill_value: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    lower_to_col = {str(col).strip().lower(): col for col in df.columns}
    if not {"x", "y", "z"}.issubset(set(lower_to_col.keys())):
        return None

    x_raw = _to_numeric_array(df[lower_to_col["x"]])
    y_raw = _to_numeric_array(df[lower_to_col["y"]])
    z_raw = _to_numeric_array(df[lower_to_col["z"]])

    value_col = _value_column(df)
    if value_col is None:
        values_raw = np.full(x_raw.shape[0], float(fill_value), dtype=np.float64)
    else:
        values_raw = _to_numeric_array(df[value_col], default_value=float(fill_value))

    valid = np.isfinite(x_raw) & np.isfinite(y_raw) & np.isfinite(z_raw)
    if not np.any(valid):
        return None

    x = x_raw[valid].astype(np.int64)
    y = y_raw[valid].astype(np.int64)
    z = z_raw[valid].astype(np.int64)
    values = values_raw[valid].astype(np.float32)
    return x, y, z, values


def _parse_xyz_by_position(df: pd.DataFrame, fill_value: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    if df.shape[1] < 3:
        return None

    x_raw = _to_numeric_array(df.iloc[:, 0])
    y_raw = _to_numeric_array(df.iloc[:, 1])
    z_raw = _to_numeric_array(df.iloc[:, 2])

    value_col = _value_column(df)
    if value_col is None:
        values_raw = np.full(x_raw.shape[0], float(fill_value), dtype=np.float64)
    else:
        values_raw = _to_numeric_array(df[value_col], default_value=float(fill_value))

    valid = np.isfinite(x_raw) & np.isfinite(y_raw) & np.isfinite(z_raw)
    if not np.any(valid):
        return None

    x = x_raw[valid].astype(np.int64)
    y = y_raw[valid].astype(np.int64)
    z = z_raw[valid].astype(np.int64)
    values = values_raw[valid].astype(np.float32)
    return x, y, z, values


def _parse_flat_index(df: pd.DataFrame, shape: tuple[int, int, int], fill_value: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if df.shape[1] == 0:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float32),
        )

    lower_to_col = {str(col).strip().lower(): col for col in df.columns}
    index_col = None
    for candidate in ("index", "unnamed: 0", "flat_index", "voxel_index"):
        if candidate in lower_to_col:
            index_col = lower_to_col[candidate]
            break
    if index_col is None:
        index_col = df.columns[0]

    flat_raw = _to_numeric_array(df[index_col])
    value_col = _value_column(df)
    if value_col is None:
        values_raw = np.full(flat_raw.shape[0], float(fill_value), dtype=np.float64)
    else:
        values_raw = _to_numeric_array(df[value_col], default_value=float(fill_value))

    valid = np.isfinite(flat_raw)
    flat = flat_raw[valid].astype(np.int64)
    values = values_raw[valid].astype(np.float32)

    _, sy, sz = shape
    yz = sy * sz
    x = flat // yz
    rem = flat % yz
    y = rem // sz
    z = rem % sz
    return x, y, z, values


def _parse_sparse_csv_to_xyz_values(
    csv_text: str,
    shape: tuple[int, int, int],
    fill_value: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = _read_sparse_csv(csv_text)
    if df.empty:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float32),
        )

    xyz = _parse_xyz_from_columns(df, fill_value=fill_value)
    if xyz is not None:
        return xyz

    if df.shape[1] >= 3:
        xyz = _parse_xyz_by_position(df, fill_value=fill_value)
        if xyz is not None:
            return xyz

    return _parse_flat_index(df, shape=shape, fill_value=fill_value)


def csv_bytes_to_dense_volume(
    csv_bytes: bytes,
    shape: Sequence[int],
    fill_value: float = 0.0,
) -> np.ndarray:
    shape_xyz = _coerce_shape(shape)
    dense = np.full(shape_xyz, float(fill_value), dtype=np.float32)
    csv_text = _decode_csv_bytes(csv_bytes)
    x, y, z, values = _parse_sparse_csv_to_xyz_values(csv_text, shape_xyz, float(fill_value))

    if x.size == 0:
        return dense

    in_bounds = (
        (x >= 0)
        & (x < shape_xyz[0])
        & (y >= 0)
        & (y < shape_xyz[1])
        & (z >= 0)
        & (z < shape_xyz[2])
    )
    if not np.all(in_bounds):
        invalid = int((~in_bounds).sum())
        raise ValueError(
            f"Found {invalid} voxels outside shape {shape_xyz}. "
            "Check coordinate convention or input shape."
        )

    dense[x, y, z] = values
    return dense


def csv_to_dense_volume(
    csv_path: str | Path,
    shape: Sequence[int],
    fill_value: float = 0.0,
) -> np.ndarray:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(path)
    return csv_bytes_to_dense_volume(path.read_bytes(), shape=shape, fill_value=fill_value)


def _orientation_to_affine_signs(orientation: str) -> tuple[float, float, float]:
    ori = str(orientation or "").strip().upper()
    if len(ori) != 3:
        raise ValueError(
            "affine_orientation must be a 3-letter code (e.g. RAS, LPS, LAS, RAI). "
            f"Received: {orientation!r}"
        )

    axis_map = (("R", "L"), ("A", "P"), ("S", "I"))
    signs: list[float] = []
    for axis_letter, (positive, negative) in zip(ori, axis_map):
        if axis_letter == positive:
            signs.append(1.0)
        elif axis_letter == negative:
            signs.append(-1.0)
        else:
            raise ValueError(f"Invalid orientation letter {axis_letter!r} in {orientation!r}.")
    return float(signs[0]), float(signs[1]), float(signs[2])


def dense_to_nifti(
    volume_xyz: np.ndarray,
    spacing: Sequence[float],
    output_path: str | Path,
    dtype: np.dtype | type | str,
    affine_orientation: str = "RAS",
) -> Path:
    if nib is None:
        raise RuntimeError("nibabel is required for NIfTI export. Install `nibabel` first.")

    if volume_xyz.ndim != 3:
        raise ValueError(f"Expected 3D volume [X,Y,Z], received shape {volume_xyz.shape}.")

    sx, sy, sz = _coerce_spacing(spacing)
    sign_x, sign_y, sign_z = _orientation_to_affine_signs(affine_orientation)
    affine = np.array(
        [
            [sign_x * sx, 0.0, 0.0, 0.0],
            [0.0, sign_y * sy, 0.0, 0.0],
            [0.0, 0.0, sign_z * sz, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cast_dtype = np.dtype(dtype)
    image = nib.Nifti1Image(volume_xyz.astype(cast_dtype, copy=False), affine)
    image.header.set_xyzt_units("mm")
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    nib.save(image, str(out_path))
    return out_path


def _default_debug_markers(shape_xyz: tuple[int, int, int]) -> list[tuple[int, int, int, float]]:
    sx, sy, sz = shape_xyz
    return [
        (10, 20, 30, 2500.0),
        (20, 10, 30, 2200.0),
        (10, 30, 20, 1900.0),
        (sx - 1, sy - 1, sz - 1, 1600.0),
    ]


def generate_orientation_debug_volume(
    shape: Sequence[int],
    markers: Iterable[tuple[int, int, int, float]] | None = None,
    background_value: float = 0.0,
) -> tuple[np.ndarray, list[dict[str, float | int]]]:
    shape_xyz = _coerce_shape(shape)
    volume = np.full(shape_xyz, float(background_value), dtype=np.float32)

    marker_list = list(markers) if markers is not None else _default_debug_markers(shape_xyz)
    kept: list[dict[str, float | int]] = []
    for x_raw, y_raw, z_raw, value_raw in marker_list:
        x = int(x_raw)
        y = int(y_raw)
        z = int(z_raw)
        value = float(value_raw)
        if not (0 <= x < shape_xyz[0] and 0 <= y < shape_xyz[1] and 0 <= z < shape_xyz[2]):
            continue
        volume[x, y, z] = value
        kept.append({"x": x, "y": y, "z": z, "value": value})

    if not kept:
        raise ValueError("No debug markers were inside bounds. Increase shape or adjust markers.")
    return volume, kept


def write_orientation_debug_nifti(
    output_path: str | Path,
    shape: Sequence[int] = DEFAULT_SHAPE,
    spacing: Sequence[float] = DEFAULT_SPACING_MM,
    affine_orientation: str = "RAS",
) -> tuple[Path, list[dict[str, float | int]]]:
    volume, markers = generate_orientation_debug_volume(shape=shape)
    path = dense_to_nifti(
        volume_xyz=volume,
        spacing=spacing,
        output_path=output_path,
        dtype=np.float32,
        affine_orientation=affine_orientation,
    )
    return path, markers


__all__ = [
    "DEFAULT_SHAPE",
    "DEFAULT_SPACING_MM",
    "csv_to_dense_volume",
    "csv_bytes_to_dense_volume",
    "dense_to_nifti",
    "generate_orientation_debug_volume",
    "write_orientation_debug_nifti",
]
