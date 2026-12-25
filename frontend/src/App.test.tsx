import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import App from './App'

afterEach(() => { cleanup(); vi.restoreAllMocks() })

const apiStatus = { service: 'test', api_version: 'v1', integrations: { supabase: 'not_configured', ai_generation: 'not_implemented' } }
const json = (body: unknown, status = 200) => ({ ok: status >= 200 && status < 300, status, json: async () => body })
const samplePreview = { dataset_id: 'dataset-1', filename: 'sample.csv', row_count: 24, columns: [{ name: 'age', dtype: 'int64', missing_values: 0, distinct_values: 20 }, { name: 'renewed', dtype: 'object', missing_values: 0, distinct_values: 2 }], preview_rows: [{ age: 22, renewed: 'no' }, { age: 24, renewed: 'yes' }] }
const trainingResult = { model_id: 'model-1', model_name: 'Logistic regression', task: 'classification', target_column: 'renewed', dataset_rows: 24, train_rows: 19, test_rows: 5, primary_metric: 'balanced_accuracy', selection_metric: 'balanced_accuracy', selection_metrics: { balanced_accuracy: 0.8, balanced_accuracy_std: 0.1 }, cross_validation_folds: 5, beats_dummy: true, warning: null, best_metrics: { accuracy: 0.8, balanced_accuracy: 0.8, f1_macro: 0.8 }, dummy_metrics: { accuracy: 0.4, balanced_accuracy: 0.5, f1_macro: 0.2857 }, comparison: [{ name: 'Logistic regression', status: 'success', error: null, metrics: { balanced_accuracy: 0.8, balanced_accuracy_std: 0.1 } }, { name: 'Random forest classifier', status: 'success', error: null, metrics: { balanced_accuracy: 0.7, balanced_accuracy_std: 0.2 } }], candidate_failures: [{ name: 'Broken candidate', error: 'Candidate training failed; check feature values and preprocessing compatibility.' }], test_prediction_preview: [{ actual: 'yes', predicted: 'yes' }, { actual: 'no', predicted: 'yes' }], note: 'Candidates are selected using cross-validation on training data only. The held-out test set was used once.' }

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
    expect(screen.getByText(/24 rows · 2 columns/i)).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText(/target column/i), { target: { value: 'renewed' } })
    fireEvent.click(screen.getByRole('button', { name: /train and compare baselines/i }))
    expect(await screen.findByRole('heading', { name: /logistic regression/i })).toBeInTheDocument()
    expect(screen.getAllByText(/dummy baseline/i).length).toBeGreaterThan(0)
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.getByText(/broken candidate:/i)).toBeInTheDocument()
    expect(screen.getByText(/held-out test predictions/i)).toBeInTheDocument()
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
