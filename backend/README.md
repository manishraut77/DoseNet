# Backend (FastAPI)

Run locally:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run.sh
```

Place your trained model here:

- `backend/models/best.pt`

Optional env template:

- `backend/.env.example`

Model inference:

- `POST /predict` now loads and runs `backend/models/best.pt`.
- `POST /predict-folder` accepts uploaded patient folder CSVs (ignores `dose.csv`).
- `POST /predict-folder-preview` returns 3 orthogonal CT+dose preview slices.
- `POST /predict-folder-download` returns downloadable sparse predicted dose CSV.

Case-based 3D viewer APIs:

- `GET /cases` list available OpenKBP cases (train/validation/test).
- `GET /cases/{id}/meta` case metadata (shape, spacing, WL, dose max).
- `GET /cases/{id}/slice?axis=axial|sagittal|coronal&index=...` linked-slice payloads for UI.
- `GET /cases/{id}/volumes/ct.nrrd`
- `GET /cases/{id}/volumes/dose.nrrd`

Notes:

- Dataset root is resolved from `OPENKBP_DATA_ROOT` (or `data/provided_data` fallback).
- Case cache is stored under `backend/cache/cases`.
- Install `pynrrd` to enable `.nrrd` export endpoints.
