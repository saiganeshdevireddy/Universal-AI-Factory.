# Universal AI Factory

A foundation for creating and managing AI models and applications. The repository contains an independently runnable React/Vite frontend and FastAPI backend. The AI Model Generator includes a local tabular classification/regression MVP using scikit-learn. Other AI generation, analysis, and deployment integrations remain unimplemented and never return fabricated results.

## Repository layout

```text
frontend/   React, TypeScript, Vite, Tailwind CSS
backend/    FastAPI API, local model workflow, optional Supabase foundation, tests
docs/       Architecture and integration notes
```

## Requirements

- Node.js 20 or newer and npm
- Python 3.11 or newer
- Supabase project only for the separate Supabase-backed project foundation; model generation does not use Supabase

## Run the backend

```powershell
cd backend
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload --host 127.0.0.1
```

The API is at `http://127.0.0.1:8000`, health check at `/health`, and versioned API at `/api/v1`. Interactive API docs are available at `/docs`.

## Run the frontend

In a second terminal:

```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev
```

Vite serves the dashboard at `http://127.0.0.1:5173`. The API is bound to `127.0.0.1:8000`. The frontend uses `VITE_API_BASE_URL` from `frontend/.env`, defaulting to `http://127.0.0.1:8000`.

## Local tabular model generator

Open **AI Model Generator**, upload a UTF-8 CSV, preview its columns, select a target and choose classification or regression. The API fits preprocessing on training rows only, compares two simple candidate models to a dummy baseline on the same held-out test split, and displays the measured metrics and test predictions. Download the generated best pipeline or upload another CSV to request predictions from it.

Uploads are limited to 10 MB, 50,000 rows, and 100 columns. Target values must be complete; classification requires at least two classes and at least five rows in every class; training needs at least 10 rows. The backend keeps at most three parsed datasets and three generated models in memory. Restarting the backend or exceeding either cache limit evicts older entries. Download model files you need to keep. Downloads use pickle-based joblib serialization, so only load model files you trust. The app never loads uploaded model files and does not persist uploaded data or generated models.

The small synthetic test/example CSV is `backend/samples/tabular_sample.csv` and is also downloadable from the generator page. It is example data, not a real-world dataset or a promise of model quality.

## Tests and build

```powershell
cd backend
python -m pytest
```

```powershell
cd frontend
npm test
npm run build
```

## Optional Supabase foundation

This separate project/storage scaffold is not needed by the local tabular model generator. The generator does not read Supabase settings, call Supabase, or send dataset/model data outside the local API.

Copy `backend/.env.example` to `backend/.env` and provide a Supabase project URL and **server-side** key. Never put a Supabase service role key in frontend variables. For a client-facing browser integration, use the anon/publishable key with Supabase Row Level Security enabled; this foundation keeps data access server-side. Apply `backend/supabase/migrations/0001_initial_schema.sql` to your Supabase project. The SQL creates profiles, projects, and a private project-assets bucket with RLS policies.

Without Supabase credentials, the API stays available and reports the integration as unconfigured. Project persistence and storage are not silently replaced with fake AI or cloud results.

## Current scope

The dashboard navigation, browser-local project workspace from the foundation branch, API health check, versioned API, configuration, structured errors, CORS, optional Supabase scaffolding, and local tabular model training are included. This model generator uses no Supabase or external AI APIs. Model generation beyond tabular baselines, model analysis, and app deployment remain incomplete.
