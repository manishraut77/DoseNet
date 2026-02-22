from __future__ import annotations

import hashlib
import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
NIFTI_CACHE_DIR = BASE_DIR / "cache" / "nifti_bundles"
DEBUG_CACHE_DIR = BASE_DIR / "cache" / "debug"
DEFAULT_SPACING_MM = (1.0, 1.0, 1.0)

# Ensure training modules are importable from both:
# - PROJECT_ROOT/data/training (preferred)
# - PROJECT_ROOT/data.training namespace fallback
for candidate in (PROJECT_ROOT / "data", PROJECT_ROOT):
    candidate_str = str(candidate)
    if candidate_str not in sys.path:
        sys.path.insert(0, candidate_str)

try:
    from data.training.general_functions import ALL_ROIS, PATIENT_SHAPE, dense_to_sparse, sparse_to_dense
    from data.training.network_functions import ModelConfig, PredictionModel, TrainingConfig
except Exception:
    from data.training.general_functions import ALL_ROIS, PATIENT_SHAPE, dense_to_sparse, sparse_to_dense
    from data.training.network_functions import ModelConfig, PredictionModel, TrainingConfig

try:
    from services.volume_conversion import (
        csv_bytes_to_dense_volume,
        dense_to_nifti,
        generate_orientation_debug_volume,
    )
except Exception:
    from backend.services.volume_conversion import (
        csv_bytes_to_dense_volume,
        dense_to_nifti,
        generate_orientation_debug_volume,
    )

try:
    from services.enhancer import enhance_ct_slice_uint8
except Exception:
    from backend.services.enhancer import enhance_ct_slice_uint8

MODEL_PATH = BASE_DIR / "models" / "best.pt"
PLAN_VARIANT_TO_TRADEOFF: dict[str, tuple[float, float]] = {
    "tumor_focused": (0.85, 0.15),
    "balanced": (0.50, 0.50),
    "oar_sparing": (0.30, 0.70),
}
LATEST_VOLUME_BUNDLE_BY_PATIENT: dict[str, str] = {}

app = FastAPI(title="DoseNet Backend", version="0.3.0")

default_cors_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
extra_cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
cors_origins = list(dict.fromkeys(default_cors_origins + extra_cors_origins))

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "Content-Disposition",
        "X-Model-Loaded",
        "X-Model-Device",
        "X-Predicted-Dose-Mean",
        "X-Predicted-Dose-Min",
        "X-Predicted-Dose-Max",
        "X-Volume-Bundle-Id",
        "X-Ct-Nifti-Url",
        "X-Dose-Nifti-Url",
        "X-Nifti-Error",
        "X-Orientation-Markers",
    ],
)

NIFTI_CACHE_DIR.mkdir(parents=True, exist_ok=True)
DEBUG_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _resolve_device() -> str:
    requested = os.getenv("MODEL_DEVICE", "").strip().lower()
    if requested in {"cpu", "cuda"}:
        if requested == "cuda" and not torch.cuda.is_available():
            return "cpu"
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def _infer_model_config_from_state_dict(state_dict: dict[str, torch.Tensor]) -> ModelConfig:
    stem_weight = state_dict.get("stem.block1.conv.weight")
    if stem_weight is None:
        return ModelConfig()

    base_channels = int(stem_weight.shape[0])
    roi_channels = max(int(stem_weight.shape[1]) - 1, 1)
    use_conditioning = any(key.startswith("conditioner.") for key in state_dict.keys())

    return ModelConfig(
        roi_channels=roi_channels,
        base_channels=base_channels,
        dropout=0.08,
        decoder_dropout=0.15,
        condition_dim=2,
        use_conditioning=use_conditioning,
    )


class FolderPredictResponse(BaseModel):
    patient_id: str
    model_loaded: bool
    plan_variant: str
    predicted_dose_mean: float
    predicted_dose_min: float
    predicted_dose_max: float
    model_device: str
    received_files: int
    used_files: list[str]


class VolumeBundleResponse(BaseModel):
    bundle_id: str
    patient_id: str
    plan_variant: str
    shape: list[int]
    spacing_mm: list[float]
    has_dose: bool
    source_dose_name: str | None
    ct_nifti_url: str
    dose_nifti_url: str | None
    patient_ct_nifti_url: str
    patient_dose_nifti_url: str | None


class OrientationDebugResponse(BaseModel):
    shape: list[int]
    spacing_mm: list[float]
    affine_orientation: str
    markers: list[dict[str, float | int]]
    nifti_url: str


class SliceEnhanceRequest(BaseModel):
    slice: list[int]
    height: int
    width: int
    strength: float | None = 1.0


class ModelService:
    def __init__(self, model_path: Path, device: str):
        self.model_path = model_path
        self.device = device
        self.predictor: PredictionModel | None = None
        self.loaded = False
        self.load_error: str | None = None

    def load(self) -> None:
        if not self.model_path.exists():
            self.predictor = None
            self.loaded = False
            self.load_error = f"Model not found at {self.model_path}"
            return

        try:
            checkpoint = torch.load(self.model_path, map_location=self.device)
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            model_cfg = _infer_model_config_from_state_dict(state_dict)

            train_cfg = TrainingConfig(amp=False, scheduler="none")
            cfg_dict = checkpoint.get("config") if isinstance(checkpoint, dict) else None
            if isinstance(cfg_dict, dict):
                for key, value in cfg_dict.items():
                    if hasattr(train_cfg, key):
                        setattr(train_cfg, key, value)
            train_cfg.amp = False
            train_cfg.scheduler = "none"

            predictor = PredictionModel.build_default(
                model_config=model_cfg,
                training_config=train_cfg,
                device=self.device,
            )
            predictor.load_checkpoint(self.model_path)
            predictor.model.eval()

            self.predictor = predictor
            self.loaded = True
            self.load_error = None
        except Exception as exc:
            self.predictor = None
            self.loaded = False
            self.load_error = str(exc)

    def ensure_loaded(self) -> None:
        if not self.loaded and self.load_error is None:
            self.load()
        if not self.loaded:
            raise RuntimeError(self.load_error or "Model could not be loaded")

    @torch.no_grad()
    def predict_dose(
        self,
        case_arrays: dict[str, np.ndarray],
        plan_variant: Literal["tumor_focused", "balanced", "oar_sparing"],
    ) -> np.ndarray:
        self.ensure_loaded()
        assert self.predictor is not None

        tradeoff = PLAN_VARIANT_TO_TRADEOFF[plan_variant]
        device = self.predictor.device

        batch = {
            "ct": torch.from_numpy(case_arrays["ct"][None, None, ...]).to(device=device, dtype=torch.float32),
            "structure_masks": torch.from_numpy(case_arrays["structure_masks"][None, ...]).to(
                device=device,
                dtype=torch.float32,
            ),
            "possible_dose_mask": torch.from_numpy(case_arrays["possible_dose_mask"][None, None, ...]).to(
                device=device,
                dtype=torch.float32,
            ),
            "tradeoff_weights": torch.tensor([tradeoff], device=device, dtype=torch.float32),
        }

        prediction = self.predictor._predict_batch(batch)
        dose = prediction[0, 0].detach().cpu().numpy().astype(np.float32)

        # Hard safety guarantee: force zero outside possible dose mask.
        dose *= case_arrays["possible_dose_mask"].astype(np.float32, copy=False)
        return dose


def _normalize_ct(ct: np.ndarray) -> np.ndarray:
    ct = np.clip(ct, 0.0, 4095.0)
    ct = ct / 4095.0
    return ct.astype(np.float32, copy=False)


def _safe_patient_id(patient_id: str) -> str:
    return "".join(ch for ch in str(patient_id or "") if ch.isalnum() or ch in {"_", "-"}) or "patient"


def _parse_uploaded_sparse_csv(filename: str, file_bytes: bytes) -> dict[str, np.ndarray | None]:
    if filename.lower() == "voxel_dimensions.csv":
        values = np.loadtxt(io.StringIO(file_bytes.decode("utf-8")), dtype=np.float32)
        return {"indices": None, "data": np.asarray(values, dtype=np.float32)}

    df = pd.read_csv(io.BytesIO(file_bytes), index_col=0)
    indices = df.index.to_numpy(dtype=np.int64)
    if "data" in df.columns and not df["data"].isna().all():
        data = df["data"].to_numpy(dtype=np.float32)
    else:
        data = None
    return {"indices": indices, "data": data}


def _load_case_arrays_from_files(files_by_name: dict[str, bytes]) -> dict[str, np.ndarray]:
    if not files_by_name:
        raise ValueError("No CSV files provided. Upload a patient folder excluding dose.csv.")

    lower_to_original = {Path(name).name.lower(): name for name in files_by_name.keys()}
    required = {"ct.csv", "possible_dose_mask.csv"}
    missing = sorted(name for name in required if name not in lower_to_original)
    if missing:
        raise ValueError(f"Missing required files: {', '.join(missing)}")

    shape = PATIENT_SHAPE

    ct_key = lower_to_original["ct.csv"]
    ct_info = _parse_uploaded_sparse_csv("ct.csv", files_by_name[ct_key])
    ct_raw = sparse_to_dense(shape, ct_info["indices"], ct_info["data"], dtype=np.float32)
    ct = _normalize_ct(ct_raw)

    possible_key = lower_to_original["possible_dose_mask.csv"]
    possible_info = _parse_uploaded_sparse_csv("possible_dose_mask.csv", files_by_name[possible_key])
    possible = sparse_to_dense(
        shape,
        possible_info["indices"],
        data=None,
        fill_value=1.0,
        dtype=np.float32,
    )
    possible = (possible > 0).astype(np.float32, copy=False)

    structure_masks = np.zeros((len(ALL_ROIS), *shape), dtype=np.float32)
    for idx, roi_name in enumerate(ALL_ROIS):
        roi_key = lower_to_original.get(f"{roi_name}.csv".lower())
        if roi_key is None:
            continue
        roi_info = _parse_uploaded_sparse_csv(roi_key, files_by_name[roi_key])
        structure_masks[idx] = sparse_to_dense(
            shape,
            roi_info["indices"],
            data=None,
            fill_value=1.0,
            dtype=np.float32,
        )

    return {
        "ct": ct,
        "possible_dose_mask": possible,
        "structure_masks": structure_masks,
    }


def _extract_spacing_mm(files_by_name: dict[str, bytes]) -> tuple[float, float, float]:
    lower_to_original = {Path(name).name.lower(): name for name in files_by_name.keys()}
    spacing_name = lower_to_original.get("voxel_dimensions.csv")
    if spacing_name is None:
        return DEFAULT_SPACING_MM

    raw = files_by_name[spacing_name]
    try:
        values = np.loadtxt(io.StringIO(raw.decode("utf-8")), dtype=np.float32).reshape(-1)
    except Exception:
        return DEFAULT_SPACING_MM
    if values.size < 3:
        return DEFAULT_SPACING_MM

    sx, sy, sz = float(abs(values[0])), float(abs(values[1])), float(abs(values[2]))
    if sx == 0 or sy == 0 or sz == 0:
        return DEFAULT_SPACING_MM
    return sx, sy, sz


def _find_file_case_insensitive(files_by_name: dict[str, bytes], expected_basename: str) -> str | None:
    needle = expected_basename.lower()
    for name in files_by_name.keys():
        if Path(name).name.lower() == needle:
            return name
    return None


def _find_preferred_dose_file(files_by_name: dict[str, bytes]) -> str | None:
    for preferred in ("predicted_dose.csv", "dose.csv"):
        match = _find_file_case_insensitive(files_by_name, preferred)
        if match is not None:
            return match

    fallback: list[str] = []
    for name in files_by_name.keys():
        base = Path(name).name.lower()
        if not base.endswith(".csv"):
            continue
        if base in {"ct.csv", "possible_dose_mask.csv", "voxel_dimensions.csv"}:
            continue
        if "dose" in base:
            fallback.append(name)
    return sorted(fallback)[0] if fallback else None


def _hash_payload(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _build_bundle_id(
    patient_id: str,
    plan_variant: str,
    ct_name: str,
    ct_payload: bytes,
    spacing_mm: tuple[float, float, float],
    dose_name: str | None,
    dose_payload: bytes | None,
    dose_override_dense: np.ndarray | None,
) -> tuple[str, str]:
    parts = [
        f"patient={_safe_patient_id(patient_id)}",
        f"plan={plan_variant}",
        f"shape={','.join(str(int(v)) for v in PATIENT_SHAPE)}",
        f"spacing={spacing_mm[0]:.6f},{spacing_mm[1]:.6f},{spacing_mm[2]:.6f}",
        f"ct={Path(ct_name).name.lower()}:{_hash_payload(ct_payload)}",
    ]
    if dose_override_dense is not None:
        payload = np.asarray(dose_override_dense, dtype=np.float32).tobytes(order="C")
        parts.append(f"dose_override={_hash_payload(payload)}")
    elif dose_name is not None and dose_payload is not None:
        parts.append(f"dose={Path(dose_name).name.lower()}:{_hash_payload(dose_payload)}")

    source_fingerprint = "|".join(parts)
    bundle_id = hashlib.sha256(source_fingerprint.encode("utf-8")).hexdigest()[:24]
    return bundle_id, source_fingerprint


def _bundle_paths(bundle_id: str) -> tuple[Path, Path, Path]:
    bundle_dir = NIFTI_CACHE_DIR / bundle_id
    meta_path = bundle_dir / "meta.json"
    ct_nifti_path = bundle_dir / "ct.nii.gz"
    dose_nifti_path = bundle_dir / "dose.nii.gz"
    return meta_path, ct_nifti_path, dose_nifti_path


def _load_bundle_meta(bundle_id: str) -> dict[str, Any]:
    meta_path, _, _ = _bundle_paths(bundle_id)
    if not meta_path.exists():
        raise FileNotFoundError(f"Bundle metadata not found for bundle_id={bundle_id}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _to_volume_bundle_response(meta: dict[str, Any]) -> VolumeBundleResponse:
    bundle_id = str(meta["bundle_id"])
    patient_id = str(meta["patient_id"])
    has_dose = bool(meta.get("has_dose", False))

    return VolumeBundleResponse(
        bundle_id=bundle_id,
        patient_id=patient_id,
        plan_variant=str(meta.get("plan_variant", "balanced")),
        shape=[int(v) for v in meta.get("shape", list(PATIENT_SHAPE))],
        spacing_mm=[float(v) for v in meta.get("spacing_mm", list(DEFAULT_SPACING_MM))],
        has_dose=has_dose,
        source_dose_name=meta.get("source_dose_name"),
        ct_nifti_url=f"/volumes/bundles/{bundle_id}/ct.nii.gz",
        dose_nifti_url=f"/volumes/bundles/{bundle_id}/dose.nii.gz" if has_dose else None,
        patient_ct_nifti_url=f"/volumes/{patient_id}/ct.nii.gz",
        patient_dose_nifti_url=f"/volumes/{patient_id}/dose.nii.gz" if has_dose else None,
    )


def _ensure_volume_bundle(
    *,
    patient_id: str,
    plan_variant: str,
    files_by_name: dict[str, bytes],
    dose_override_dense: np.ndarray | None = None,
    dose_override_name: str | None = None,
) -> dict[str, Any]:
    if not files_by_name:
        raise ValueError("No CSV files provided.")

    ct_name = _find_file_case_insensitive(files_by_name, "ct.csv")
    if ct_name is None:
        raise ValueError("Missing required file: ct.csv")

    spacing_mm = _extract_spacing_mm(files_by_name)
    dose_name = None
    dose_payload: bytes | None = None
    if dose_override_dense is not None:
        dose_name = dose_override_name or "predicted_dose.csv"
    else:
        dose_name = _find_preferred_dose_file(files_by_name)
        if dose_name is not None:
            dose_payload = files_by_name[dose_name]

    bundle_id, source_fingerprint = _build_bundle_id(
        patient_id=patient_id,
        plan_variant=plan_variant,
        ct_name=ct_name,
        ct_payload=files_by_name[ct_name],
        spacing_mm=spacing_mm,
        dose_name=dose_name,
        dose_payload=dose_payload,
        dose_override_dense=dose_override_dense,
    )
    meta_path, ct_nifti_path, dose_nifti_path = _bundle_paths(bundle_id)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    if meta_path.exists():
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        has_dose = bool(cached.get("has_dose", False))
        if ct_nifti_path.exists() and (not has_dose or dose_nifti_path.exists()):
            LATEST_VOLUME_BUNDLE_BY_PATIENT[_safe_patient_id(patient_id)] = bundle_id
            return cached

    shape_xyz = tuple(int(v) for v in PATIENT_SHAPE)
    ct_dense = csv_bytes_to_dense_volume(files_by_name[ct_name], shape=shape_xyz, fill_value=0.0)
    ct_int16 = np.clip(np.rint(ct_dense), -32768, 32767).astype(np.int16, copy=False)
    dense_to_nifti(
        volume_xyz=ct_int16,
        spacing=spacing_mm,
        output_path=ct_nifti_path,
        dtype=np.int16,
        affine_orientation="RAS",
    )

    dose_dense: np.ndarray | None = None
    if dose_override_dense is not None:
        dose_dense = np.asarray(dose_override_dense, dtype=np.float32)
        if dose_dense.shape != shape_xyz:
            raise ValueError(
                f"Dose override shape mismatch. Expected {shape_xyz}, received {dose_dense.shape}."
            )
    elif dose_name is not None:
        dose_dense = csv_bytes_to_dense_volume(files_by_name[dose_name], shape=shape_xyz, fill_value=0.0)
        dose_dense = dose_dense.astype(np.float32, copy=False)

    if dose_dense is not None:
        dense_to_nifti(
            volume_xyz=dose_dense,
            spacing=spacing_mm,
            output_path=dose_nifti_path,
            dtype=np.float32,
            affine_orientation="RAS",
        )

    meta: dict[str, Any] = {
        "bundle_id": bundle_id,
        "patient_id": _safe_patient_id(patient_id),
        "plan_variant": plan_variant,
        "shape": [int(v) for v in shape_xyz],
        "spacing_mm": [float(v) for v in spacing_mm],
        "has_dose": dose_dense is not None,
        "source_ct_name": ct_name,
        "source_dose_name": dose_name,
        "source_fingerprint": source_fingerprint,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    LATEST_VOLUME_BUNDLE_BY_PATIENT[_safe_patient_id(patient_id)] = bundle_id
    return meta


def _serve_bundle_volume_file(bundle_id: str, kind: Literal["ct", "dose"]) -> FileResponse:
    meta = _load_bundle_meta(bundle_id)
    _, ct_nifti_path, dose_nifti_path = _bundle_paths(bundle_id)
    safe_patient_id = str(meta.get("patient_id", "patient"))

    if kind == "ct":
        if not ct_nifti_path.exists():
            raise HTTPException(status_code=404, detail="CT NIfTI artifact not found")
        return FileResponse(
            path=str(ct_nifti_path),
            media_type="application/gzip",
            filename=f"{safe_patient_id}_ct.nii.gz",
        )

    if not bool(meta.get("has_dose", False)):
        raise HTTPException(status_code=404, detail="Dose NIfTI artifact not available for this bundle")
    if not dose_nifti_path.exists():
        raise HTTPException(status_code=404, detail="Dose NIfTI artifact not found")
    return FileResponse(
        path=str(dose_nifti_path),
        media_type="application/gzip",
        filename=f"{safe_patient_id}_dose.nii.gz",
    )


async def _collect_uploaded_csv_files(
    files: list[UploadFile],
    *,
    include_dose: bool = False,
) -> tuple[dict[str, bytes], int]:
    files_by_name: dict[str, bytes] = {}
    received = 0
    for upload in files:
        received += 1
        name = Path(upload.filename or "").name
        if not name:
            continue
        lower_name = name.lower()
        if not lower_name.endswith(".csv"):
            continue
        if not include_dose and lower_name == "dose.csv":
            continue
        files_by_name[name] = await upload.read()
    return files_by_name, received


def _dose_volume_to_sparse_csv_bytes(dose_volume: np.ndarray) -> bytes:
    indices, values = dense_to_sparse(dose_volume, threshold=0.0)
    out_df = pd.DataFrame(index=indices.astype(np.int64), data={"data": values.astype(np.float32)})
    return out_df.to_csv().encode("utf-8")


def _predict_dose_from_files(
    files_by_name: dict[str, bytes],
    plan_variant: Literal["tumor_focused", "balanced", "oar_sparing"],
) -> tuple[np.ndarray, list[str]]:
    case_arrays = _load_case_arrays_from_files(files_by_name)
    dose_volume = model_service.predict_dose(case_arrays, plan_variant=plan_variant)
    return dose_volume, sorted(files_by_name.keys())


def _ensure_orientation_debug_artifacts(
    shape_xyz: tuple[int, int, int],
    spacing_mm: tuple[float, float, float],
    affine_orientation: str = "RAS",
) -> tuple[Path, list[dict[str, float | int]]]:
    token = (
        f"{shape_xyz[0]}x{shape_xyz[1]}x{shape_xyz[2]}|"
        f"{spacing_mm[0]:.6f},{spacing_mm[1]:.6f},{spacing_mm[2]:.6f}|"
        f"{affine_orientation.upper()}"
    )
    bundle_id = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
    nifti_path = DEBUG_CACHE_DIR / f"orientation_{bundle_id}.nii.gz"
    marker_path = DEBUG_CACHE_DIR / f"orientation_{bundle_id}.json"

    if nifti_path.exists() and marker_path.exists():
        markers = json.loads(marker_path.read_text(encoding="utf-8"))
        return nifti_path, markers

    debug_volume, markers = generate_orientation_debug_volume(shape=shape_xyz)
    dense_to_nifti(
        volume_xyz=debug_volume,
        spacing=spacing_mm,
        output_path=nifti_path,
        dtype=np.float32,
        affine_orientation=affine_orientation,
    )
    marker_path.write_text(json.dumps(markers, indent=2), encoding="utf-8")
    return nifti_path, markers


MODEL_DEVICE = _resolve_device()
model_service = ModelService(model_path=MODEL_PATH, device=MODEL_DEVICE)
model_service.load()


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "DoseNet inference backend is running"}


@app.get("/health")
def health() -> dict[str, object]:
    if not model_service.loaded and MODEL_PATH.exists() and model_service.load_error is None:
        model_service.load()

    status = "ok" if model_service.loaded else "degraded"
    return {
        "status": status,
        "model_path": str(MODEL_PATH),
        "model_exists": MODEL_PATH.exists(),
        "model_loaded": model_service.loaded,
        "model_device": model_service.device,
        "model_load_error": model_service.load_error,
    }


@app.post("/enhance_slice")
def enhance_slice(req: SliceEnhanceRequest) -> dict[str, object]:
    try:
        height = int(req.height)
        width = int(req.width)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=400, detail=f"Invalid slice dimensions: {exc}") from exc

    if height <= 0 or width <= 0:
        raise HTTPException(status_code=400, detail="height and width must be positive integers.")

    expected = height * width
    if len(req.slice) != expected:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Slice length mismatch. Expected {expected} values for shape {height}x{width}, "
                f"received {len(req.slice)}."
            ),
        )

    arr = np.asarray(req.slice, dtype=np.uint8).reshape((height, width))
    out = enhance_ct_slice_uint8(arr, strength=req.strength if req.strength is not None else 1.0)
    return {
        "slice": out.reshape(-1).tolist(),
        "height": height,
        "width": width,
    }


@app.post("/predict-folder", response_model=FolderPredictResponse)
async def predict_folder(
    patient_id: str = Form(...),
    plan_variant: Literal["tumor_focused", "balanced", "oar_sparing"] = Form("balanced"),
    files: list[UploadFile] = File(...),
) -> FolderPredictResponse:
    try:
        files_by_name, received = await _collect_uploaded_csv_files(files)
        dose_volume, used_files = _predict_dose_from_files(files_by_name, plan_variant=plan_variant)

        return FolderPredictResponse(
            patient_id=patient_id,
            model_loaded=model_service.loaded,
            plan_variant=plan_variant,
            predicted_dose_mean=float(dose_volume.mean()),
            predicted_dose_min=float(dose_volume.min()),
            predicted_dose_max=float(dose_volume.max()),
            model_device=model_service.device,
            received_files=received,
            used_files=used_files,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/predict-folder-download")
async def predict_folder_download(
    patient_id: str = Form(...),
    plan_variant: Literal["tumor_focused", "balanced", "oar_sparing"] = Form("balanced"),
    files: list[UploadFile] = File(...),
):
    try:
        files_by_name, _ = await _collect_uploaded_csv_files(files)
        dose_volume, _ = _predict_dose_from_files(files_by_name, plan_variant=plan_variant)
        csv_bytes = _dose_volume_to_sparse_csv_bytes(dose_volume)

        safe_patient_id = _safe_patient_id(patient_id)
        filename = f"{safe_patient_id}_predicted_dose.csv"

        bundle_meta: dict[str, Any] | None = None
        nifti_error: str | None = None
        try:
            bundle_meta = _ensure_volume_bundle(
                patient_id=patient_id,
                plan_variant=plan_variant,
                files_by_name=files_by_name,
                dose_override_dense=dose_volume,
                dose_override_name=filename,
            )
        except Exception as bundle_exc:
            nifti_error = str(bundle_exc)

        headers = {
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Model-Loaded": str(model_service.loaded).lower(),
            "X-Model-Device": model_service.device,
            "X-Predicted-Dose-Mean": f"{float(dose_volume.mean()):.6f}",
            "X-Predicted-Dose-Min": f"{float(dose_volume.min()):.6f}",
            "X-Predicted-Dose-Max": f"{float(dose_volume.max()):.6f}",
        }
        if bundle_meta is not None:
            bundle_id = str(bundle_meta["bundle_id"])
            headers["X-Volume-Bundle-Id"] = bundle_id
            headers["X-Ct-Nifti-Url"] = f"/volumes/bundles/{bundle_id}/ct.nii.gz"
            headers["X-Dose-Nifti-Url"] = f"/volumes/bundles/{bundle_id}/dose.nii.gz"
        if nifti_error:
            headers["X-Nifti-Error"] = nifti_error

        return StreamingResponse(io.BytesIO(csv_bytes), media_type="text/csv", headers=headers)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/volumes/prepare", response_model=VolumeBundleResponse)
async def prepare_volumes(
    patient_id: str = Form(...),
    plan_variant: Literal["tumor_focused", "balanced", "oar_sparing"] = Form("balanced"),
    files: list[UploadFile] = File(...),
) -> VolumeBundleResponse:
    try:
        files_by_name, _ = await _collect_uploaded_csv_files(files, include_dose=True)
        meta = _ensure_volume_bundle(
            patient_id=patient_id,
            plan_variant=plan_variant,
            files_by_name=files_by_name,
        )
        return _to_volume_bundle_response(meta)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/volumes/bundles/{bundle_id}/ct.nii.gz")
def get_ct_nifti_from_bundle(bundle_id: str):
    try:
        return _serve_bundle_volume_file(bundle_id, kind="ct")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/volumes/bundles/{bundle_id}/dose.nii.gz")
def get_dose_nifti_from_bundle(bundle_id: str):
    try:
        return _serve_bundle_volume_file(bundle_id, kind="dose")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/volumes/{patient_id}/ct.nii.gz")
def get_latest_ct_nifti(patient_id: str):
    safe_patient_id = _safe_patient_id(patient_id)
    bundle_id = LATEST_VOLUME_BUNDLE_BY_PATIENT.get(safe_patient_id)
    if bundle_id is None:
        raise HTTPException(status_code=404, detail=f"No prepared volume bundle for patient_id={safe_patient_id}")
    return _serve_bundle_volume_file(bundle_id, kind="ct")


@app.get("/volumes/{patient_id}/dose.nii.gz")
def get_latest_dose_nifti(patient_id: str):
    safe_patient_id = _safe_patient_id(patient_id)
    bundle_id = LATEST_VOLUME_BUNDLE_BY_PATIENT.get(safe_patient_id)
    if bundle_id is None:
        raise HTTPException(status_code=404, detail=f"No prepared volume bundle for patient_id={safe_patient_id}")
    return _serve_bundle_volume_file(bundle_id, kind="dose")


@app.get("/volumes/debug/orientation", response_model=OrientationDebugResponse)
def get_orientation_debug_info(
    shape_x: int = 128,
    shape_y: int = 128,
    shape_z: int = 128,
    spacing_x: float = 1.0,
    spacing_y: float = 1.0,
    spacing_z: float = 1.0,
) -> OrientationDebugResponse:
    shape_xyz = (int(shape_x), int(shape_y), int(shape_z))
    spacing_mm = (float(abs(spacing_x)), float(abs(spacing_y)), float(abs(spacing_z)))
    _, markers = _ensure_orientation_debug_artifacts(shape_xyz=shape_xyz, spacing_mm=spacing_mm)
    query = (
        f"shape_x={shape_xyz[0]}&shape_y={shape_xyz[1]}&shape_z={shape_xyz[2]}&"
        f"spacing_x={spacing_mm[0]}&spacing_y={spacing_mm[1]}&spacing_z={spacing_mm[2]}"
    )
    return OrientationDebugResponse(
        shape=[shape_xyz[0], shape_xyz[1], shape_xyz[2]],
        spacing_mm=[spacing_mm[0], spacing_mm[1], spacing_mm[2]],
        affine_orientation="RAS",
        markers=markers,
        nifti_url=f"/volumes/debug/orientation.nii.gz?{query}",
    )


@app.get("/volumes/debug/orientation.nii.gz")
def get_orientation_debug_nifti(
    shape_x: int = 128,
    shape_y: int = 128,
    shape_z: int = 128,
    spacing_x: float = 1.0,
    spacing_y: float = 1.0,
    spacing_z: float = 1.0,
):
    shape_xyz = (int(shape_x), int(shape_y), int(shape_z))
    spacing_mm = (float(abs(spacing_x)), float(abs(spacing_y)), float(abs(spacing_z)))
    nifti_path, markers = _ensure_orientation_debug_artifacts(shape_xyz=shape_xyz, spacing_mm=spacing_mm)
    marker_header = ";".join(
        f"{marker['x']},{marker['y']},{marker['z']}={marker['value']}" for marker in markers
    )
    return FileResponse(
        path=str(nifti_path),
        media_type="application/gzip",
        filename="orientation_debug.nii.gz",
        headers={"X-Orientation-Markers": marker_header},
    )
