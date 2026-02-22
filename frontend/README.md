# Frontend (React + Vite)

Run locally:

```bash
cd frontend
npm install
npm run dev
```

Set backend URL:

- copy `.env.example` to `.env`
- set `VITE_API_BASE_URL` (optional, direct call), or
- set `VITE_API_PROXY_TARGET` (used by dev proxy for `/api`).

Viewer:

- Uses backend case APIs (`/cases`, `/cases/{id}/meta`, `/cases/{id}/slice`) for linked axial/sagittal/coronal viewing.
- Dose overlay controls: opacity + threshold.
- Provides quick links to `ct.nrrd` and `dose.nrrd`.
