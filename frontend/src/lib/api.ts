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

async function readApiError(response: Response): Promise<Error> {
  let message = `Request failed (${response.status})`
  try {
    const body = await response.json() as { error?: { message?: string; details?: { candidate_failures?: { name: string; error: string }[] } } }
    message = body.error?.message ?? message
    const failures = body.error?.details?.candidate_failures
    if (failures?.length) message += ` ${failures.map(failure => `${failure.name}: ${failure.error}`).join(' ' )}`
  } catch { /* Preserve status message for non-JSON errors. */ }
  return new Error(message)
}

export async function previewDataset(file: File): Promise<DatasetPreview> {
  const form = new FormData(); form.append('file', file)
  const response = await fetch(`${modelApiBase}/datasets/preview`, { method: 'POST', body: form })
  if (!response.ok) throw await readApiError(response)
  return response.json() as Promise<DatasetPreview>
}

export async function getDatasetIntelligence(datasetId: string, signal?: AbortSignal): Promise<DatasetIntelligence> {
  const response = await fetch(`${modelApiBase}/datasets/${encodeURIComponent(datasetId)}/intelligence`, { method: 'POST', signal })
  if (!response.ok) throw await readApiError(response)
  return response.json() as Promise<DatasetIntelligence>
}

export async function trainTabularModel(datasetId: string, targetColumn: string, task: 'classification' | 'regression'): Promise<TrainingResult> {
  const response = await fetch(`${modelApiBase}/train`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ dataset_id: datasetId, target_column: targetColumn, task }) })
  if (!response.ok) throw await readApiError(response)
  return response.json() as Promise<TrainingResult>
}

export async function downloadGeneratedModel(modelId: string): Promise<Blob> {
  const response = await fetch(`${modelApiBase}/models/${encodeURIComponent(modelId)}/download`)
  if (!response.ok) throw await readApiError(response)
  return response.blob()
}

export async function predictWithGeneratedModel(modelId: string, file: File): Promise<PredictionResult> {
  const form = new FormData(); form.append('file', file)
  const response = await fetch(`${modelApiBase}/models/${encodeURIComponent(modelId)}/predict`, { method: 'POST', body: form })
  if (!response.ok) throw await readApiError(response)
  return response.json() as Promise<PredictionResult>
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
  const response = await fetch(`${baseUrl}/api/v1/projects${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${accessToken}`, ...init.headers },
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
