# Universal AI Factory

A foundation for creating and managing AI models and applications. The repository contains an independently runnable React/Vite frontend and FastAPI backend. The AI Model Generator includes a local tabular classification/regression MVP using scikit-learn. The platform includes a connected Model Analyzer for completed tabular training runs. Provider-backed model analysis, application generation and deployment remain future integrations.

## Repository layout

```text
frontend/   React, TypeScript, Vite, Tailwind CSS
backend/    FastAPI API, local model workflow, optional Supabase foundation, tests
docs/       Architecture and integration notes
```

## Requirements

- Node.js 20 or newer and npm
- Python 3.11 or newer
- Supabase project for authentication and project storage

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

Uploads are limited to 10 MB, 50,000 rows, and 100 columns. Target values must be complete; classification requires at least two classes and at least five rows in every class; training needs at least 10 rows. Training also limits rows, cells, classes and encoded features. The defaults can be lowered or adjusted within validated bounds using `MAX_TRAINING_ROWS`, `MAX_TRAINING_CELLS`, `MAX_CLASSIFICATION_CLASSES`, `MAX_CATEGORY_VALUES` and `MAX_ENCODED_FEATURES`. Inputs exceeding these limits are rejected.

The backend keeps up to two datasets and two models per account, with global capacity limits. Only the owner's older entries may be evicted. Entries expire after one hour of inactivity, and restarting the backend clears all entries. Download model files you need to keep. Downloads use pickle-based joblib serialization, so only load model files you trust. The app never loads uploaded model files and does not persist uploaded data or generated models.

The small synthetic test/example CSV is `backend/samples/tabular_sample.csv` and is also downloadable from the generator page. It is example data, not a real-world dataset or a promise of model quality.

## Dataset Manager

Upload a CSV from Dataset Manager or AI Model Generator to add it to the current dashboard session. Select a dataset to inspect its preview, column metadata and quality report, or use it for training. Removing an entry removes it from the session catalog only.

The catalog clears on sign-out, account change or page reload. Dataset contents remain in the backend process and may expire or be evicted. Re-upload the CSV if a dataset becomes unavailable. No persistent dataset storage is provided.

## Model Analyzer

After training in AI Model Generator, open Model Analyzer to view the latest completed run, candidate comparisons, baseline metrics and classification confusion matrix. The report is held in the signed-in dashboard session and clears on sign-out, account change or page reload. It does not persist model artifacts.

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

## Supabase configuration

Supabase authentication is required for project and model APIs. Dataset and model contents remain in the local backend process. Supabase verifies the caller's identity.

Copy both environment templates:

```powershell
Copy-Item backend/.env.example backend/.env
Copy-Item frontend/.env.example frontend/.env
```

Set the same Supabase project URL in both files. Set `SUPABASE_ANON_KEY` in the backend file and `VITE_SUPABASE_ANON_KEY` in the frontend file to the project's anon/publishable key. Do not use or expose a service role key. The backend verifies each user's Supabase Auth access token and creates a request-scoped Supabase client with the anon key and that user's bearer token, so Postgres RLS applies to project queries.

In Supabase Auth, enable the Email provider and add `http://localhost:5173` to the allowed redirect URLs for local development. Restart Vite and the backend after saving the environment files.

Apply migrations in order from the Supabase SQL Editor or your own Supabase migration workflow:

1. `backend/supabase/migrations/0001_initial_schema.sql`
2. `backend/supabase/migrations/0002_auth_project_policies.sql`

This repository does not apply migrations to your Supabase project. The second migration backfills existing auth profiles, adds update timestamps, restricts profile column updates to `display_name` and `avatar_url`, and adds owner-only update/delete policies for stored project assets.

Without Supabase credentials, the frontend shows a setup message and project routes return a configuration error; project data is never replaced with local storage or sample projects.

## Manual two-account isolation check

After configuring Supabase and applying both migrations, open two separate browser profiles and sign up as Account A and Account B. Create one project under each account. Confirm each Projects page lists only its own project. In Account B's browser DevTools Network panel, inspect an authenticated project request and use its request pattern to try Account A's project ID with Account B's token for `GET`, `PUT`, and `DELETE`. Expected: `GET` and `PUT` return `404`, `DELETE` returns `404`, and Account A's project remains unchanged. Repeat in the other direction. Keep access tokens in the browser only; do not paste them into source files, issue trackers, or chat. **RLS isolation is not verified until this procedure is run against the configured Supabase project.**

## Current scope

The dashboard includes Supabase sign-up/login/logout and session restore, protected pages, authenticated owner-scoped project CRUD, API health/versioning and the local tabular model workflow. The Dataset Manager provides a session-only catalog of uploaded CSV previews and connects them to the Model Generator. Provider-backed model generation and app deployment remain incomplete.
