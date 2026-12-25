# Architecture foundation

## Runtime boundaries

- `frontend/` is a standalone Vite single-page app. It calls the backend over HTTP and does not contain server credentials.
- `backend/` is a standalone FastAPI service. HTTP routes are versioned under `/api/v1`; `/health` is an unversioned process health endpoint.
- Supabase is the planned identity, PostgreSQL, and object-storage provider. The server-side client is initialized only when environment settings are present.

## Current contracts

- `GET /health`: process health.
- `GET /api/v1/status`: API version and integration readiness.
- `/api/v1/projects`: authenticated list/create routes and authenticated `/{project_id}` read/update/delete routes. Every request verifies its Supabase Auth bearer token and uses an isolated Supabase client initialized with the anon key and that user's token.
- Future AI/model/app workflows must return provider-backed results and job state. Until then, UI surfaces explain the integration status and do not invent outputs.

## Security and data

The initial SQL migration links profiles and projects to Supabase Auth UUIDs, enables row-level security, and provisions a private `project-assets` bucket. Migration `0002_auth_project_policies.sql` backfills profiles, adds `updated_at` triggers, limits authenticated profile updates to `display_name` and `avatar_url`, and adds owner-only storage object update/delete policies. Do not use a service role key. The API verifies the token with Supabase Auth, derives project `owner_id` from the verified user, and includes owner filters in every query in addition to RLS.

The frontend uses Supabase Auth session persistence and attaches the current access token to every project API request. Project records are read and changed only through the API; project content is not stored in browser local storage.

The database migrations have not been applied to a user's Supabase project here. RLS isolation still requires the documented two-account manual test against a real configured project.

## Next implementation steps

1. Apply both SQL migrations in the target Supabase project and run the documented two-account RLS isolation check.
2. Implement authenticated storage upload/download routes with file constraints.
3. Add provider interfaces, asynchronous job tracking, and real integrations for model/application generation.
4. Add deployment configuration, observability, rate limits, and end-to-end tests.
