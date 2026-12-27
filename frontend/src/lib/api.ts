import { supabase } from './supabase'
import { accountForToken, isCurrentAccount, requestSignal } from './accountScope'

const baseUrl = import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000'

export type ApiStatus = { service: string; api_version: string; integrations: { supabase: string; ai_generation: string } }

export async function getApiStatus(): Promise<ApiStatus> {
  const response = await fetch(`${baseUrl}/api/v1/status`)
  if (!response.ok) throw new Error(`API returned ${response.status}`)
  return response.json() as Promise<ApiStatus>
}

export const modelGeneratorBaseUrl = `${baseUrl}/api/v1/model-generator`
const modelApiBase = modelGeneratorBaseUrl
export type DatasetPreview = { dataset_id: string; filename: string; row_count: number; columns: { name: string; dtype: string; missing_values: number; distinct_values: number }[]; preview_rows: Record<string, unknown>[] }
export type ClassificationMetrics = { accuracy: number; balanced_accuracy: number; precision: number; recall: number; f1_score: number; class_labels: unknown[]; confusion_matrix: number[][] }
export type RegressionMetrics = { mae: number; mse: number; rmse: number; r2: number }
export type EvaluationMetrics = ClassificationMetrics | RegressionMetrics
export type LegacyClassificationMetrics = Pick<ClassificationMetrics, 'accuracy' | 'balanced_accuracy'> & { f1_macro: number }
export type LegacyRegressionMetrics = Pick<RegressionMetrics, 'rmse' | 'r2'>
export type LegacyMetrics = LegacyClassificationMetrics | LegacyRegressionMetrics
export type CandidateEvaluation = { name: string; status: 'success' | 'failed'; metrics: Record<string, number>; error: string | null; evaluation_metrics: EvaluationMetrics | null; evaluation_error: string | null }
export type TrainingResult = { model_id: string; model_name: string; task: 'classification' | 'regression'; target_column: string; dataset_rows: number; train_rows: number; test_rows: number; missing_target_rows: number; primary_metric: string; selection_metric: string; selection_metrics: Record<string, number>; cross_validation_folds: number; beats_dummy: boolean; warning: string | null; best_metrics: LegacyMetrics; dummy_metrics: LegacyMetrics; evaluation_metrics: EvaluationMetrics; dummy_evaluation_metrics: EvaluationMetrics; comparison: CandidateEvaluation[]; candidate_failures: { name: string; error: string }[]; test_prediction_preview: { actual: unknown; predicted: unknown }[]; prediction_preview_count: number; note: string }
export type DatasetIntelligenceColumn = {
  name: string; dtype: string; inferred_type: 'numeric' | 'categorical' | 'boolean' | 'datetime' | 'text' | 'unknown'
  missing_count: number; missing_percent: number; distinct_count: number; distinct_percent: number; is_constant: boolean; non_finite_count: number
  numeric_summary: { min: number; max: number; mean: number; median: number; std: number; q1: number; q3: number; outlier_count: number } | null
  categorical_summary: { top_values: { value: string; category_id: number; value_truncated: boolean; count: number; percent: number }[] } | null
  datetime_summary: { earliest: string; latest: string } | null
  text_summary: { median_length: number; max_length: number } | null
}
export type DatasetIntelligence = {
  dataset_id: string; filename: string; row_count: number; column_count: number
  quality: { duplicate_rows: number; missing_cells: number; total_cells: number; complete_rows: number; missing_percent: number }
  columns: DatasetIntelligenceColumn[]
  warnings: { code: 'DUPLICATE_ROWS' | 'ALL_MISSING' | 'CONSTANT_COLUMN' | 'HIGH_MISSINGNESS' | 'HIGH_CARDINALITY' | 'IQR_OUTLIERS' | 'NON_FINITE_NUMERIC'; severity: 'info' | 'warning'; message: string; columns: string[] }[]
}
export type PredictionResult = { model_id: string; model_name: string; task: 'classification' | 'regression'; prediction_count: number; predictions: unknown[]; preview_limited: boolean }

export class ApiError extends Error {
  constructor(message: string, public readonly status: number, public readonly code?: string) {
    super(message)
    this.name = 'ApiError'
  }
}

export function isDatasetUnavailable(error: unknown): boolean {
  return error instanceof ApiError && error.status === 404 && error.code === 'MODEL_RESOURCE_UNAVAILABLE'
}

async function readApiError(response: Response): Promise<ApiError> {
  let message = `Request failed (${response.status})`
  let code: string | undefined
  try {
    const body = await response.json() as { error?: { code?: string; message?: string; details?: { candidate_failures?: { name: string; error: string }[] } } }
    message = body.error?.message ?? message
    code = body.error?.code
    const failures = body.error?.details?.candidate_failures
    if (failures?.length) message += ` ${failures.map(failure => `${failure.name}: ${failure.error}`).join(' ' )}`
  } catch { /* Preserve status message for non-JSON errors. */ }
  return new ApiError(message, response.status, code)
}

const EXPIRED_SESSION_MESSAGE = 'Your session expired. Please sign in again.'

async function authenticatedFetch(url: string, accessToken: string, init: RequestInit = {}): Promise<Response> {
  if (!accessToken) throw new Error(EXPIRED_SESSION_MESSAGE)
  const account = accountForToken(accessToken)
  const send = async (token: string) => {
    if (!isCurrentAccount(account)) throw new Error('Your session changed. Please try again.')
    const headers = new Headers(init.headers)
    headers.set('Authorization', `Bearer ${token}`)
    const linked = requestSignal(account, init.signal)
    try { return await fetch(url, { ...init, headers, signal: linked.signal }) }
    catch (error) { linked.dispose(); throw error }
  }
  const response = await send(accessToken)
  if (response.status !== 401) return response

  if (!isCurrentAccount(account)) throw new Error('Your session changed. Please try again.')
  let nextToken: string | undefined
  let invalidSession = false
  try {
    const refreshed = await supabase?.auth.refreshSession()
    if (!refreshed?.error && refreshed?.data.session?.user.id === account.userId) nextToken = refreshed.data.session.access_token
    const error = refreshed?.error as { name?: string; code?: string } | null | undefined
    invalidSession = error?.name === 'AuthSessionMissingError' || ['refresh_token_not_found', 'refresh_token_already_used', 'session_not_found', 'invalid_grant'].includes(error?.code ?? '')
  } catch { /* A transport failure leaves the current session intact. */ }
  if (!isCurrentAccount(account)) throw new Error('Your session changed. Please try again.')
  if (nextToken) {
    const retried = await send(nextToken)
    if (retried.status !== 401) return retried
    invalidSession = true
  }
  if (invalidSession && isCurrentAccount(account)) {
    try { await supabase?.auth.signOut({ scope: 'local' }) } catch { /* Preserve the safe error. */ }
    throw new Error(EXPIRED_SESSION_MESSAGE)
  }
  throw new Error('Authentication is temporarily unavailable. Please try again.')
}

export async function previewDataset(file: File, accessToken: string): Promise<DatasetPreview> {
  const form = new FormData(); form.append('file', file)
  const response = await authenticatedFetch(`${modelApiBase}/datasets/preview`, accessToken, { method: 'POST', body: form })
  if (!response.ok) throw await readApiError(response)
  return response.json() as Promise<DatasetPreview>
}

export async function getDatasetIntelligence(datasetId: string, accessToken: string, signal?: AbortSignal): Promise<DatasetIntelligence> {
  const response = await authenticatedFetch(`${modelApiBase}/datasets/${encodeURIComponent(datasetId)}/intelligence`, accessToken, { method: 'POST', signal })
  if (!response.ok) throw await readApiError(response)
  return response.json() as Promise<DatasetIntelligence>
}

export async function trainTabularModel(datasetId: string, targetColumn: string, task: 'classification' | 'regression', accessToken: string): Promise<TrainingResult> {
  const response = await authenticatedFetch(`${modelApiBase}/train`, accessToken, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ dataset_id: datasetId, target_column: targetColumn, task }) })
  if (!response.ok) throw await readApiError(response)
  return response.json() as Promise<TrainingResult>
}

export async function downloadGeneratedModel(modelId: string, accessToken: string): Promise<Blob> {
  const response = await authenticatedFetch(`${modelApiBase}/models/${encodeURIComponent(modelId)}/download`, accessToken)
  if (!response.ok) throw await readApiError(response)
  return response.blob()
}

export async function predictWithGeneratedModel(modelId: string, file: File, accessToken: string): Promise<PredictionResult> {
  const form = new FormData(); form.append('file', file)
  const response = await authenticatedFetch(`${modelApiBase}/models/${encodeURIComponent(modelId)}/predict`, accessToken, { method: 'POST', body: form })
  if (!response.ok) throw await readApiError(response)
  return response.json() as Promise<PredictionResult>
}

export async function downloadSampleCsv(accessToken: string): Promise<Blob> {
  const response = await authenticatedFetch(`${modelApiBase}/sample`, accessToken)
  if (!response.ok) throw await readApiError(response)
  return response.blob()
}

export type Project = {
  id: string
  owner_id: string
  name: string
  description: string
  project_type: 'application' | 'model' | 'agent'
  created_at: string
  updated_at: string
}
export type ProjectInput = Pick<Project, 'name' | 'description' | 'project_type'>

async function projectRequest<T>(path: string, accessToken: string, init: RequestInit = {}): Promise<T> {
  const response = await authenticatedFetch(`${baseUrl}/api/v1/projects${path}`, accessToken, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...init.headers },
  })
  if (!response.ok) {
    let message = `Request failed (${response.status})`
    try {
      const body = await response.json() as { error?: { message?: string } }
      message = body.error?.message ?? message
    } catch { /* Keep the status-based message if there is no JSON error body. */ }
    throw new Error(message)
  }
  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

export const listProjects = (token: string) => projectRequest<Project[]>('', token)
export const createProject = (token: string, input: ProjectInput) => projectRequest<Project>('', token, { method: 'POST', body: JSON.stringify(input) })
export const getProject = (token: string, id: string) => projectRequest<Project>(`/${encodeURIComponent(id)}`, token)
export const updateProject = (token: string, id: string, input: ProjectInput) => projectRequest<Project>(`/${encodeURIComponent(id)}`, token, { method: 'PUT', body: JSON.stringify(input) })
export const deleteProject = (token: string, id: string) => projectRequest<void>(`/${encodeURIComponent(id)}`, token, { method: 'DELETE' })
