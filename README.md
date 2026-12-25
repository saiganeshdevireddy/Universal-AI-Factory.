# Universal AI Factory

A foundation for creating and managing AI models and applications. The repository contains an independently runnable React/Vite frontend and FastAPI backend. AI generation, training, analysis, and deployment integrations are intentionally not implemented yet; the UI labels these as coming soon and the API returns a clear `501` response rather than fabricated results.

## Repository layout

```text
frontend/   React, TypeScript, Vite, Tailwind CSS
backend/    FastAPI API, settings, routers, Supabase adapters, tests
docs/       Architecture and integration notes
```

## Requirements

- Node.js 20 or newer and npm
- Python 3.11 or newer
- Supabase project only if you want to enable Supabase-backed data and storage

## Run the backend

```powershell
cd backend
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload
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

Vite serves the dashboard at `http://localhost:5173`. Set `VITE_API_BASE_URL` in `frontend/.env` if the backend is hosted elsewhere. The default is `http://127.0.0.1:8000`.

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

## Supabase setup

Copy `backend/.env.example` to `backend/.env` and provide a Supabase project URL and **server-side** key. Never put a Supabase service role key in frontend variables. For a client-facing browser integration, use the anon/publishable key with Supabase Row Level Security enabled; this foundation keeps data access server-side. Apply `backend/supabase/migrations/0001_initial_schema.sql` to your Supabase project. The SQL creates profiles, projects, and a private project-assets bucket with RLS policies.

Without Supabase credentials, the API stays available and reports the integration as unconfigured. Project persistence and storage are not silently replaced with fake AI or cloud results.

## Current scope

The dashboard navigation, local project workspace interactions, API health check, versioned API, configuration, structured errors, CORS, Supabase client/storage foundation, and automated tests are included. Authentication flows, database CRUD, uploads, AI provider calls, model training/analysis, and app deployment require follow-up implementation and credentials.
