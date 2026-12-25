import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import App from './App'

afterEach(() => { cleanup(); vi.restoreAllMocks() })

const apiStatus = { service: 'test', api_version: 'v1', integrations: { supabase: 'not_configured', ai_generation: 'not_implemented' } }
const json = (body: unknown, status = 200) => ({ ok: status >= 200 && status < 300, status, json: async () => body })
const samplePreview = { dataset_id: 'dataset-1', filename: 'sample.csv', row_count: 24, columns: [{ name: 'age', dtype: 'int64', missing_values: 0, distinct_values: 20 }, { name: 'renewed', dtype: 'object', missing_values: 0, distinct_values: 2 }], preview_rows: [{ age: 22, renewed: 'no' }, { age: 24, renewed: 'yes' }] }
const intelligenceResult = { dataset_id: 'dataset-1', filename: 'sample.csv', row_count: 24, column_count: 2, quality: { duplicate_rows: 0, missing_cells: 0, total_cells: 48, complete_rows: 24, missing_percent: 0 }, columns: [], warnings: [] }
const trainingResult = {
  model_id: 'model-1', model_name: 'Logistic regression', task: 'classification', target_column: 'renewed', dataset_rows: 24, train_rows: 19, test_rows: 5, missing_target_rows: 0,
  primary_metric: 'balanced_accuracy', selection_metric: 'balanced_accuracy', selection_metrics: { balanced_accuracy: 0.8, balanced_accuracy_std: 0.1 }, cross_validation_folds: 5, beats_dummy: true, warning: null,
  best_metrics: { accuracy: 0.8, balanced_accuracy: 0.8, f1_macro: 0.8 }, dummy_metrics: { accuracy: 0.4, balanced_accuracy: 0.5, f1_macro: 0.2857 },
  evaluation_metrics: { accuracy: 0.8, balanced_accuracy: 0.8, precision: 0.8, recall: 0.8, f1_score: 0.8, class_labels: ['no', 'yes'], confusion_matrix: [[2, 0], [1, 2]] },
  dummy_evaluation_metrics: { accuracy: 0.4, balanced_accuracy: 0.5, precision: 0.2, recall: 0.5, f1_score: 0.2857, class_labels: ['no', 'yes'], confusion_matrix: [[0, 2], [1, 2]] },
  comparison: [
    { name: 'Logistic regression', status: 'success', metrics: { balanced_accuracy: 0.8, balanced_accuracy_std: 0.1 }, error: null, evaluation_metrics: { accuracy: 0.8, balanced_accuracy: 0.8, precision: 0.8, recall: 0.8, f1_score: 0.8, class_labels: ['no', 'yes'], confusion_matrix: [[2, 0], [1, 2]] }, evaluation_error: null },
    { name: 'Random forest classifier', status: 'success', metrics: { balanced_accuracy: 0.7, balanced_accuracy_std: 0.1 }, error: null, evaluation_metrics: { accuracy: 0.7, balanced_accuracy: 0.7, precision: 0.7, recall: 0.7, f1_score: 0.7, class_labels: ['no', 'yes'], confusion_matrix: [[2, 0], [1, 1]] }, evaluation_error: null },
  ],
  candidate_failures: [{ name: 'Broken candidate', error: 'Candidate training failed; check feature values and preprocessing compatibility.' }],
  test_prediction_preview: [{ actual: 'yes', predicted: 'yes' }, { actual: 'no', predicted: 'yes' }], prediction_preview_count: 2, note: 'Candidates are selected using training-only cross-validation and evaluated on a shared held-out split.',
}
const regressionResult = {
  model_id: 'regression-model', model_name: 'Ridge regression', task: 'regression', target_column: 'price', dataset_rows: 30, train_rows: 24, test_rows: 6, missing_target_rows: 0,
  primary_metric: 'rmse', selection_metric: 'rmse', selection_metrics: { rmse: 1.2, rmse_std: 0.2 }, cross_validation_folds: 5, beats_dummy: true, warning: null,
  best_metrics: { rmse: Math.sqrt(2), r2: 0.9 }, dummy_metrics: { rmse: Math.sqrt(20), r2: 0.1 },
  evaluation_metrics: { mae: 1, mse: 2, rmse: Math.sqrt(2), r2: 0.9 }, dummy_evaluation_metrics: { mae: 4, mse: 20, rmse: Math.sqrt(20), r2: 0.1 },
  comparison: [{ name: 'Ridge regression', status: 'success', metrics: { rmse: 1.2, rmse_std: 0.2 }, error: null, evaluation_metrics: { mae: 1, mse: 2, rmse: Math.sqrt(2), r2: 0.9 }, evaluation_error: null }],
  candidate_failures: [], test_prediction_preview: [{ actual: 10, predicted: 9 }], prediction_preview_count: 1, note: 'Candidates are evaluated on the same held-out split.',
}

describe('dashboard navigation and interactions', () => {
  it('renders overview and navigates to the existing model generator page', () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(json(apiStatus)))
    render(<App />)
    expect(screen.getByRole('heading', { name: /good morning/i })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /ai model generator/i }))
    expect(screen.getByRole('heading', { name: /ai model generator/i })).toBeInTheDocument()
    expect(screen.getByLabelText(/dataset csv/i)).toBeInTheDocument()
  })

  it('uploads a CSV, previews it and shows trained metrics and held-out predictions', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/api/v1/status')) return json(apiStatus)
      if (url.endsWith('/datasets/preview')) return json(samplePreview)
      if (url.endsWith('/datasets/dataset-1/intelligence')) return json(intelligenceResult)
      if (url.endsWith('/model-generator/train')) return json(trainingResult)
      if (url.endsWith('/models/model-1/predict')) return json({ model_id: 'model-1', model_name: 'Logistic regression', task: 'classification', prediction_count: 2, predictions: ['yes', 'no'], preview_limited: false })
      return json({ error: { message: 'Unexpected request' } }, 404)
    })
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: /ai model generator/i }))
    fireEvent.change(screen.getByLabelText(/dataset csv/i), { target: { files: [new File(['age,renewed\n22,no'], 'sample.csv', { type: 'text/csv' })] } })
    fireEvent.click(screen.getByRole('button', { name: /upload and preview/i }))
    expect(await screen.findByRole('heading', { name: /dataset preview/i })).toBeInTheDocument()
    expect(screen.getAllByText(/24 rows · 2 columns/i).length).toBeGreaterThan(0)
    fireEvent.change(screen.getByLabelText(/target column/i), { target: { value: 'renewed' } })
    fireEvent.click(screen.getByRole('button', { name: /train and compare baselines/i }))
    expect(await screen.findByRole('heading', { name: /logistic regression/i })).toBeInTheDocument()
    expect(screen.getAllByText(/dummy baseline/i).length).toBeGreaterThan(0)
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.getByText(/broken candidate:/i)).toBeInTheDocument()
    expect(screen.getByText(/held-out test predictions/i)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: /selected model confusion matrix/i })).toBeInTheDocument()
    expect(screen.getAllByRole('columnheader', { name: 'no' })).toHaveLength(2)
    const confusionTable = screen.getByRole('heading', { name: /selected model confusion matrix/i }).closest('.test-predictions')?.querySelector('table')
    expect(confusionTable).not.toBeNull()
    const firstConfusionRow = within(confusionTable as HTMLTableElement).getAllByRole('row')[1]
    expect(within(firstConfusionRow).getByRole('columnheader', { name: 'no' })).toBeInTheDocument()
    expect(within(firstConfusionRow).getAllByRole('cell').map(cell => cell.textContent)).toEqual(['2', '0'])
    expect(screen.getByText('Selected').closest('tr')).toHaveClass('best-row')
    expect(screen.getByRole('columnheader', { name: /precision/i })).toBeInTheDocument()
    expect(fetchMock.mock.calls.some(([url]) => String(url).endsWith('/model-generator/train'))).toBe(true)
    fireEvent.change(screen.getByLabelText(/prediction csv/i), { target: { files: [new File(['age,renewed\n28,yes'], 'new.csv', { type: 'text/csv' })] } })
    fireEvent.click(screen.getByRole('button', { name: /run predictions/i }))
    expect(await screen.findByText(/2 predictions from logistic regression/i)).toBeInTheDocument()
  })

  it('shows CSV validation errors returned by the API', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => String(input).endsWith('/api/v1/status')
      ? json(apiStatus)
      : json({ error: { code: 'INVALID_MODEL_INPUT', message: 'Target column has 3 missing values.' } }, 422))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: /ai model generator/i }))
    fireEvent.change(screen.getByLabelText(/dataset csv/i), { target: { files: [new File(['x,y'], 'data.csv', { type: 'text/csv' })] } })
    fireEvent.click(screen.getByRole('button', { name: /upload and preview/i }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/target column has 3 missing values/i)
    expect(screen.getByRole('button', { name: /train and compare baselines/i })).toBeDisabled()
  })

  it('shows structured failures when every candidate model fails', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/api/v1/status')) return json(apiStatus)
      if (url.endsWith('/datasets/preview')) return json(samplePreview)
      return json({ error: {
        code: 'CANDIDATE_TRAINING_FAILED',
        message: 'No candidate model could train. Review the candidate failure details.',
        details: { candidate_failures: [{ name: 'Broken regressor', error: 'Candidate training failed; check feature values and preprocessing compatibility.' }] },
      } }, 422)
    })
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: /ai model generator/i }))
    fireEvent.change(screen.getByLabelText(/dataset csv/i), { target: { files: [new File(['feature,target\n1,2'], 'data.csv', { type: 'text/csv' })] } })
    fireEvent.click(screen.getByRole('button', { name: /upload and preview/i }))
    await screen.findByRole('heading', { name: /dataset preview/i })
    fireEvent.change(screen.getByLabelText(/target column/i), { target: { value: 'renewed' } })
    fireEvent.click(screen.getByRole('button', { name: /train and compare baselines/i }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/broken regressor: candidate training failed/i)
  })

  it('renders regression evaluation metrics without a confusion matrix', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/api/v1/status')) return json(apiStatus)
      if (url.endsWith('/datasets/preview')) return json(samplePreview)
      if (url.endsWith('/datasets/dataset-1/intelligence')) return json(intelligenceResult)
      return json(regressionResult)
    })
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: /ai model generator/i }))
    fireEvent.change(screen.getByLabelText(/dataset csv/i), { target: { files: [new File(['size,price\n1,2'], 'data.csv', { type: 'text/csv' })] } })
    fireEvent.click(screen.getByRole('button', { name: /upload and preview/i }))
    await screen.findByRole('heading', { name: /dataset preview/i })
    fireEvent.change(screen.getByLabelText(/target column/i), { target: { value: 'renewed' } })
    fireEvent.change(screen.getByLabelText(/task type/i), { target: { value: 'regression' } })
    fireEvent.click(screen.getByRole('button', { name: /train and compare baselines/i }))
    expect(await screen.findByRole('heading', { name: /ridge regression/i })).toBeInTheDocument()
    expect(screen.getByRole('columnheader', { name: 'mae' })).toBeInTheDocument()
    expect(screen.getByRole('columnheader', { name: 'mse' })).toBeInTheDocument()
    expect(screen.getByRole('columnheader', { name: 'rmse' })).toBeInTheDocument()
    expect(screen.getByRole('columnheader', { name: 'r2' })).toBeInTheDocument()
    expect(screen.getByText('1.4142')).toBeInTheDocument()
    expect(screen.getByText('0.9000')).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: /confusion matrix/i })).not.toBeInTheDocument()
  })

  it('keeps the existing local project workspace interactions on main', () => {
    localStorage.clear()
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('offline')))
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: /projects/i }))
    fireEvent.click(screen.getByRole('button', { name: /new project/i }))
    fireEvent.change(screen.getByLabelText(/project name/i), { target: { value: 'Test workspace' } })
    fireEvent.click(screen.getByRole('button', { name: /create project/i }))
    expect(screen.getByRole('heading', { name: 'Test workspace' })).toBeInTheDocument()
    expect(localStorage.getItem('uaf-projects')).toContain('Test workspace')
  })
})
