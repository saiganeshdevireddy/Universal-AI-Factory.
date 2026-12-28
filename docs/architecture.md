# Architecture foundation

## Runtime boundaries

- `frontend/` is an independently runnable Vite single-page app and contains no server credentials.
- `backend/` is an independently runnable FastAPI service. Routes are versioned under `/api/v1`; `/health` is process health.
- Supabase provides Auth, PostgreSQL and private project asset storage. Project API routes verify bearer tokens and use a request-scoped anon-key client carrying that user's token; no service role key is used.
- The tabular model generator and dataset intelligence workflow run locally. Supabase verifies the caller's identity, while dataset and model contents stay in the backend process.

## Current contracts

- `GET /health` and `GET /api/v1/status` expose health and integration readiness.
- `/api/v1/projects` supports authenticated list/create and `/{project_id}` read/update/delete. Ownership comes from the verified token and queries include owner filters.
- `POST /api/v1/model-generator/datasets/preview` parses a bounded CSV and caches it under the verified user ID. Up to two datasets and two models per user are retained, with global limits of 12 each and dataset memory limits of 32 MiB per user and 128 MiB globally. Only an owner's own entries can be evicted. Global overflow is rejected.
- `POST /api/v1/model-generator/datasets/{id}/intelligence` profiles an independent locked snapshot and returns dimensions, quality, bounded summaries, and coded warnings without returning row data.
- `POST /api/v1/model-generator/train` selects candidates using training-only cross-validation, then evaluates the winner and dummy baseline on one shared held-out split. Class count, categorical cardinality, encoded features, training rows and cells are bounded before fitting.
- Model download and prediction operate on process-owned model IDs. Uploaded model files are never deserialized.

## Security and data

CSV request bodies are capped at 10 MB before full consumption; datasets are limited to 50,000 rows and 100 columns. Host values are restricted to local hosts, POST Origins must be configured CORS origins when present, and ambiguous security-sensitive headers are rejected. Dataset and model caches are bounded and process-local, and are lost on restart/eviction.

Model requests are authenticated before body buffering. Admission permits four in-flight requests globally and two per account. Two concurrent work slots globally and one per account cover parsing, profiling, training, prediction and serialization. Entries expire after one hour of inactivity, with expired entries removed on the next cache access. Training also limits starts to five per account and 60 globally per rolling hour. Failed starts consume the hourly allowance, while active slots are released when work finishes.

Run one backend worker. Registries, admission slots and quotas are process-local. Multiple workers would have separate caches and multiply the limits. Shared storage and coordination are required before scaling out. CPU work has structural bounds but no hard execution timeout or process isolation.

## Known limitations

- There is no hard process memory cap. Dataset byte accounting estimates cached DataFrame memory only and excludes models and temporary allocations.
- Running synchronous jobs cannot be stopped on demand. Client disconnect and cancellation behavior has not been tested.
- A full global cache rejects new entries when it cannot make room by evicting the requesting owner's entries. Entries expire after one hour of inactivity and are removed on the next cache access.
- The authentication verification pool has a global limit of eight concurrent calls and no per-client limit.
- Live Supabase authentication and cross-account isolation remain unverified against a configured project.

Migration `0001_initial_schema.sql` defines profiles/projects, RLS, and the private project-assets bucket. Migration `0002_auth_project_policies.sql` backfills profiles, adds `updated_at` triggers, restricts profile updates to `display_name` and `avatar_url`, and adds owner-only project asset update/delete policies. Migrations are not automatically applied. Future dataset/model persistence belongs in migration `0003` or later; do not edit 0001 or 0002.

The frontend restores Supabase Auth sessions and attaches access tokens to project API requests. Project records are managed by FastAPI, not browser local storage. Real RLS isolation still requires the documented two-account test against a configured Supabase project.

## Dataset intelligence thresholds

The profile is descriptive and does not alter training input. Native boolean/numeric dtypes are detected directly; string values are boolean when all non-empty values are among `true/false`, `yes/no`, or `y/n` and have at most two distinct values. Datetimes are inferred when at least 90% of non-empty values parse. Other strings are text when median length is at least 80 characters, otherwise categorical. Numeric summaries exclude non-finite values; standard deviation is population standard deviation (`ddof=0`). Outliers use 1.5 × IQR fences. Categorical summaries return at most five frequent values. Warnings have stable codes for duplicate rows, all-missing/constant columns, high missingness/cardinality, IQR outliers, and non-finite numeric values.

## Follow-up work

1. Apply migrations and run the two-account project isolation check in the target Supabase project.
2. Add persistent dataset/model metadata and private artifact storage in a later round with ownership checks.
3. Add resource/time controls and process isolation for larger or untrusted workloads.
4. Implement real provider-backed AI generation and deployment separately.


## Production security and operations

Set `APP_ENV=production`, `ALLOWED_HOSTS` to comma-separated API host names
without ports, and `CORS_ORIGINS` to exact HTTPS frontend origins. Supply an
HTTPS `SUPABASE_URL` and the public `SUPABASE_ANON_KEY` through the hosting
platform's environment configuration. Production rejects local defaults and
known privileged keys. Frontend Vite variables are public build-time values;
never put a service-role key in them.

Terminate TLS at a trusted ingress and redirect HTTP at the edge before sending
credentials. Run Uvicorn with one worker and trust forwarded headers only from
the actual proxy addresses using `--proxy-headers --forwarded-allow-ips=<proxy-ip>`.
Alternatively terminate TLS directly and use `--no-proxy-headers`. The app
requires an HTTPS ASGI scheme in production except on `/health` and `/ready`
for internal probes. Configure ingress host validation and request rate,
connection and body time limits as well. Do not trust arbitrary forwarded
headers. Authentication uses bearer tokens and Supabase browser storage;
the API does not issue authentication cookies.

`/health` is liveness. `/ready` checks the configured Supabase Auth health
endpoint with a two-second total asynchronous deadline and a five-second cache.
Expired results are never served as success while a refresh is in progress.
Concurrent refreshes return not ready until the active probe finishes. A failed probe
returns 503 without provider details. This does not verify database RLS or
live user sessions. Run the documented two-account check separately.

Non-model request bodies are limited to 64 KiB. Model uploads retain their
existing limits. The router rejects unknown routes without buffering. Protected
project and model requests verify identity before body buffering. Authenticated
buffering admits at most 16 requests globally and four per verified user.
Separate public-write capacity is four globally and two per client address.
Body reads have a 30-second total deadline. Model work retains its separate
limits. Verification admission is bounded before entering the shared thread
pool.

These limits are process-local and do not replace ingress rate limits,
connection limits or a hard memory cap. A flood of invalid bearer tokens can
still occupy the verification pool before identity is known. Configure
per-client rate limits at the trusted ingress. Proxy addresses must be
configured correctly for client-based limits to be meaningful.
The model registry and quotas require a single worker.

The full npm audit may flag Vitest, Tinypool and jsdom development tooling.
Run `npm audit --omit=dev` separately to assess deployed dependencies. Keep
test tooling off public networks and review supported upgrades with test
coverage before changing major versions.
