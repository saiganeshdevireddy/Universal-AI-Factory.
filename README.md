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

The dashboard navigation, Supabase sign-up/login/logout and session restore, protected pages, authenticated owner-scoped project CRUD, API health check, versioned API, configuration, structured errors, CORS, Supabase client/storage foundation, and automated tests are included. Dataset uploads, AI provider calls, model training/analysis, and app deployment require follow-up implementation and credentials.
