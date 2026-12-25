# Architecture foundation

## Runtime boundaries

- `frontend/` is a standalone Vite single-page app. It calls the backend over HTTP and does not contain server credentials.
- `backend/` is a standalone FastAPI service. HTTP routes are versioned under `/api/v1`; `/health` is an unversioned process health endpoint.
- Supabase is the planned identity, PostgreSQL, and object-storage provider. The server-side client is initialized only when environment settings are present.

## Current contracts

- `GET /health`: process health.
- `GET /api/v1/status`: API version and integration readiness.
- `/api/v1/projects`: explicitly returns `501` until authenticated persistence is implemented.
- Future AI/model/app workflows must return provider-backed results and job state. Until then, UI surfaces explain the integration status and do not invent outputs.

## Security and data

The initial SQL migration links profiles and projects to Supabase Auth UUIDs, enables row-level security, and provisions a private `project-assets` bucket with project-owner policies. Do not expose a service role key to the browser. Before enabling writes, implement and test request authentication and authorization in the API.

## Next implementation steps

1. Add Supabase Auth session handling and validated API bearer-token verification.
2. Implement owner-scoped project CRUD and migration/application workflow.
3. Implement signed or authenticated storage upload/download routes with file constraints.
4. Add provider interfaces, asynchronous job tracking, and real integrations for model/application generation.
5. Add deployment configuration, observability, rate limits, and end-to-end tests.
