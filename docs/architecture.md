# Architecture foundation

## Runtime boundaries

- `frontend/` is a standalone Vite single-page app. It calls the backend over HTTP and does not contain server credentials.
- `backend/` is a standalone FastAPI service. HTTP routes are versioned under `/api/v1`; `/health` is an unversioned process health endpoint.
- Supabase is the planned identity, PostgreSQL, and object-storage provider. The server-side client is initialized only when environment settings are present.
- The tabular model generator is a separate local-only workflow. Its endpoints use in-memory data/model registries and require no Supabase or external AI API.

## Current contracts

- `GET /health`: process health.
- `GET /api/v1/status`: API version and integration readiness.
- `/api/v1/projects`: explicitly returns `501` until authenticated persistence is implemented.
- `POST /api/v1/model-generator/datasets/preview`: validates a bounded CSV and caches up to three parsed datasets in process memory.
- `POST /api/v1/model-generator/datasets/{id}/intelligence`: snapshots the cached DataFrame under the registry lock and returns deterministic dimensions, quality, column types, bounded summaries, and coded warnings. Profiling does not mutate the cached dataset or return row data.
- `POST /api/v1/model-generator/train`: makes a deterministic holdout split, selects candidates with stratified (classification) or ordinary (regression) cross-validation on training rows only, then uses the untouched test split once to report the selected model and dummy baseline. Classification selection uses mean balanced accuracy; regression selection uses mean RMSE. The selected pipeline is refit on all training rows and cached. If it does not beat the dummy on the test report, the response includes a warning. CV fold count is capped at five and reduced to the smallest training class count; configurations with fewer than two examples per class cannot be cross-validated. At most three models remain in memory.
- `GET /api/v1/model-generator/models/{id}/download`: serializes only a pipeline trained by this process.
- `POST /api/v1/model-generator/models/{id}/predict`: predicts from a bounded CSV using a process-owned model ID. No endpoint loads a model file supplied by a user.
- Future AI/model/app workflows must return provider-backed results and job state. Until then, UI surfaces explain the integration status and do not invent outputs.

## Security and data

The optional initial SQL migration links profiles and projects to Supabase Auth UUIDs, enables row-level security, and provisions a private `project-assets` bucket with project-owner policies. The model-generator flow does not read Supabase credentials or call Supabase. CSV bytes are capped at 10 MB before parsing; datasets are limited to 50,000 rows and 100 columns. Parsed datasets and trained models live only in bounded in-process registries and disappear on restart/eviction. User-uploaded model files are never deserialized.

## Dataset intelligence thresholds

The profile is descriptive and does not alter training input. It identifies native boolean and numeric dtypes directly; string values are considered boolean when all non-empty values are among `true/false`, `yes/no`, or `y/n` and there are at most two distinct values. Datetimes are inferred when at least 90% of non-empty values parse. Other string columns are classified as text when their median value length is at least 80 characters, otherwise categorical. Numeric summaries exclude non-finite values, and standard deviation is the population standard deviation (`ddof=0`). Outliers are counted outside the standard 1.5 × IQR fences. Categorical summaries return at most five most frequent values. Labels longer than 120 characters are truncated; a deterministic category ID distinguishes different full values without returning their omitted suffix. Warnings use stable codes: `DUPLICATE_ROWS` for any duplicate rows; `ALL_MISSING` for columns with no present values; `CONSTANT_COLUMN` for one distinct present value; `HIGH_MISSINGNESS` at 50% or more missing; `HIGH_CARDINALITY` for categorical/boolean columns with at least 20 distinct values and at least 90% distinctness; `IQR_OUTLIERS` when at least one value exceeds the IQR fences; and `NON_FINITE_NUMERIC` when numeric infinities are excluded from summaries.

## Next implementation steps

1. Apply the optional Supabase schema in a separate approved round if persistent projects are needed.
2. Add stronger resource/time controls and process isolation before using larger or untrusted workloads.
3. Add real provider integrations only in a separately approved round.
