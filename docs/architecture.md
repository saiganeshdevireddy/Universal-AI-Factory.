# Architecture foundation

## Runtime boundaries

- `frontend/` is an independently runnable Vite single-page app and contains no server credentials.
- `backend/` is an independently runnable FastAPI service. Routes are versioned under `/api/v1`; `/health` is process health.
- Supabase provides Auth, PostgreSQL and private project asset storage. Project API routes verify bearer tokens and use a request-scoped anon-key client carrying that user's token; no service role key is used.
- The tabular model generator and dataset intelligence workflow are local-only and do not use Supabase or external AI APIs.

## Current contracts

- `GET /health` and `GET /api/v1/status` expose health and integration readiness.
- `/api/v1/projects` supports authenticated list/create and `/{project_id}` read/update/delete. Ownership comes from the verified token and queries include owner filters.
- `POST /api/v1/model-generator/datasets/preview` parses a bounded CSV and caches at most three datasets in process memory.
- `POST /api/v1/model-generator/datasets/{id}/intelligence` profiles an independent locked snapshot and returns dimensions, quality, bounded summaries, and coded warnings without returning row data.
- `POST /api/v1/model-generator/train` selects candidates using training-only cross-validation, then evaluates the winner and dummy baseline on one shared held-out split. The model cache holds at most three pipelines.
- Model download and prediction operate on process-owned model IDs. Uploaded model files are never deserialized.

## Security and data

CSV request bodies are capped at 10 MB before full consumption; datasets are limited to 50,000 rows and 100 columns. Host values are restricted to local hosts, POST Origins must be configured CORS origins when present, and ambiguous security-sensitive headers are rejected. Dataset and model caches are bounded and process-local, and are lost on restart/eviction.

Migration `0001_initial_schema.sql` defines profiles/projects, RLS, and the private project-assets bucket. Migration `0002_auth_project_policies.sql` backfills profiles, adds `updated_at` triggers, restricts profile updates to `display_name` and `avatar_url`, and adds owner-only project asset update/delete policies. Migrations are not automatically applied. Future dataset/model persistence belongs in migration `0003` or later; do not edit 0001 or 0002.

The frontend restores Supabase Auth sessions and attaches access tokens to project API requests. Project records are managed by FastAPI, not browser local storage. Real RLS isolation still requires the documented two-account test against a configured Supabase project.

## Dataset intelligence thresholds

The profile is descriptive and does not alter training input. Native boolean/numeric dtypes are detected directly; string values are boolean when all non-empty values are among `true/false`, `yes/no`, or `y/n` and have at most two distinct values. Datetimes are inferred when at least 90% of non-empty values parse. Other strings are text when median length is at least 80 characters, otherwise categorical. Numeric summaries exclude non-finite values; standard deviation is population standard deviation (`ddof=0`). Outliers use 1.5 × IQR fences. Categorical summaries return at most five frequent values. Warnings have stable codes for duplicate rows, all-missing/constant columns, high missingness/cardinality, IQR outliers, and non-finite numeric values.

## Follow-up work

1. Apply migrations and run the two-account project isolation check in the target Supabase project.
2. Add persistent dataset/model metadata and private artifact storage in a later round with ownership checks.
3. Add resource/time controls and process isolation for larger or untrusted workloads.
4. Implement real provider-backed AI generation and deployment separately.
