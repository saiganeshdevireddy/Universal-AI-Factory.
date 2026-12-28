import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { Session } from '@supabase/supabase-js'
import App from './App'

const authMocks = vi.hoisted(() => ({ getSession: vi.fn(), refreshSession: vi.fn(), signInWithPassword: vi.fn(), signUp: vi.fn(), signOut: vi.fn(), onAuthStateChange: vi.fn() }))
vi.mock('./lib/supabase', () => ({ supabase: { auth: authMocks }, supabaseConfigured: true }))
const session = { access_token: 'test-access-token', token_type: 'bearer', expires_in: 3600, expires_at: 9999999999, refresh_token: 'refresh', user: { id: 'user-1', app_metadata: {}, user_metadata: { display_name: 'Avery Example' }, aud: 'authenticated', created_at: '2025-01-01', email: 'avery@example.test' } } as Session
beforeEach(() => { authMocks.getSession.mockImplementation(async () => ({ data: { session }, error: null })); authMocks.signInWithPassword.mockResolvedValue({ data: { session }, error: null }); authMocks.signUp.mockResolvedValue({ data: { session: null }, error: null }); authMocks.signOut.mockResolvedValue({ error: null }); authMocks.onAuthStateChange.mockReturnValue({ data: { subscription: { unsubscribe: vi.fn() } } }) })

afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.clearAllMocks() })

const apiStatus = { service: 'test', api_version: 'v1', integrations: { supabase: 'not_configured', ai_generation: 'not_implemented' } }
const json = (body: unknown, status = 200) => ({ ok: status >= 200 && status < 300, status, json: async () => JSON.parse(JSON.stringify(body)) as unknown })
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
  it('aborts pending account work and clears the dashboard when the user changes', async () => {
    let finishUpload!: (value: ReturnType<typeof json>) => void
    let uploadSignal: AbortSignal | null | undefined
    const pending = new Promise<ReturnType<typeof json>>(resolve => { finishUpload = resolve })
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url.endsWith('/datasets/preview')) { uploadSignal = init?.signal; return pending }
      return url.endsWith('/api/v1/status') ? json(apiStatus) : json([])
    }))
    render(<App />)
    await screen.findByRole('heading', { name: /welcome, avery/i })
    fireEvent.click(screen.getByRole('button', { name: /ai model generator/i }))
    fireEvent.change(screen.getByLabelText(/dataset csv/i), { target: { files: [new File(['a,b\n1,2'], 'private.csv')] } })
    fireEvent.click(screen.getByRole('button', { name: /upload and preview/i }))
    await waitFor(() => expect(uploadSignal).toBeDefined())
    const other = { ...session, access_token: 'other-token', user: { ...session.user, id: 'user-2', user_metadata: { display_name: 'Blair Example' } } } as Session
    const change = authMocks.onAuthStateChange.mock.calls[0][0] as (event: string, value: Session | null) => void
    act(() => change('SIGNED_IN', other))
    expect(uploadSignal?.aborted).toBe(true)
    expect(await screen.findByRole('heading', { name: /welcome, blair/i })).toBeInTheDocument()
    await act(async () => { finishUpload(json({ ...samplePreview, filename: 'private.csv' })); await pending })
    fireEvent.click(screen.getByRole('button', { name: /ai model generator/i }))
    expect(screen.queryByText(/private\.csv/i)).not.toBeInTheDocument()
  })

  it('never retries an old account request with a different account token', async () => {
    let finishRefresh!: (value: unknown) => void
    authMocks.refreshSession.mockReturnValue(new Promise(resolve => { finishRefresh = resolve }))
    const calls: string[] = []
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url.endsWith('/datasets/preview')) { calls.push(new Headers(init?.headers).get('Authorization') ?? ''); return json({}, 401) }
      return url.endsWith('/api/v1/status') ? json(apiStatus) : json([])
    }))
    render(<App />)
    await screen.findByRole('heading', { name: /welcome, avery/i })
    fireEvent.click(screen.getByRole('button', { name: /ai model generator/i }))
    fireEvent.change(screen.getByLabelText(/dataset csv/i), { target: { files: [new File(['a,b\n1,2'], 'private.csv')] } })
    fireEvent.click(screen.getByRole('button', { name: /upload and preview/i }))
    await waitFor(() => expect(authMocks.refreshSession).toHaveBeenCalled())
    const other = { ...session, access_token: 'other-token', user: { ...session.user, id: 'user-2', user_metadata: { display_name: 'Blair Example' } } } as Session
    const change = authMocks.onAuthStateChange.mock.calls[0][0] as (event: string, value: Session | null) => void
    act(() => change('SIGNED_IN', other))
    await act(async () => { finishRefresh({ data: { session: other }, error: null }); await Promise.resolve() })
    expect(calls).toEqual(['Bearer test-access-token'])
    expect(authMocks.signOut).not.toHaveBeenCalled()
    expect(await screen.findByRole('heading', { name: /welcome, blair/i })).toBeInTheDocument()
  })

  it('retries with the refreshed token for the same account', async () => {
    authMocks.refreshSession.mockResolvedValue({ data: { session: { ...session, access_token: 'refreshed-token' } }, error: null })
    const calls: string[] = []
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url.endsWith('/datasets/preview')) {
        const token = new Headers(init?.headers).get('Authorization') ?? ''; calls.push(token)
        return token === 'Bearer refreshed-token' ? json(samplePreview) : json({}, 401)
      }
      if (url.endsWith('/intelligence')) return json(intelligenceResult)
      return url.endsWith('/api/v1/status') ? json(apiStatus) : json([])
    }))
    render(<App />)
    await screen.findByRole('heading', { name: /welcome, avery/i })
    fireEvent.click(screen.getByRole('button', { name: /ai model generator/i }))
    fireEvent.change(screen.getByLabelText(/dataset csv/i), { target: { files: [new File(['a,b\n1,2'], 'sample.csv')] } })
    fireEvent.click(screen.getByRole('button', { name: /upload and preview/i }))
    await screen.findByRole('heading', { name: /dataset preview/i })
    expect(calls).toEqual(['Bearer test-access-token', 'Bearer refreshed-token'])
  })

  it('keeps the session when the authentication provider is temporarily unavailable', async () => {
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/datasets/preview')) return json({ error: { code: 'AUTH_PROVIDER_UNAVAILABLE', message: 'Authentication is temporarily unavailable.' } }, 503)
      return url.endsWith('/api/v1/status') ? json(apiStatus) : json([])
    }))
    render(<App />)
    await screen.findByRole('heading', { name: /welcome, avery/i })
    fireEvent.click(screen.getByRole('button', { name: /ai model generator/i }))
    fireEvent.change(screen.getByLabelText(/dataset csv/i), { target: { files: [new File(['a,b\n1,2'], 'sample.csv')] } })
    fireEvent.click(screen.getByRole('button', { name: /upload and preview/i }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/temporarily unavailable/i)
    expect(authMocks.signOut).not.toHaveBeenCalled()
  })
  it('renders overview and navigates to the existing model generator page', async () => {
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => String(input).endsWith('/api/v1/status') ? json(apiStatus) : json([])))
    render(<App />)
    expect(await screen.findByRole('heading', { name: /welcome, avery/i })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /ai model generator/i }))
    expect(screen.getByRole('heading', { name: /ai model generator/i })).toBeInTheDocument()
    expect(screen.getByLabelText(/dataset csv/i)).toBeInTheDocument()
  })

  it('uploads a CSV, previews it and shows trained metrics and held-out predictions', async () => {
    authMocks.getSession.mockImplementation(async () => ({ data: { session }, error: null }))
    const fetchMock = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
      const url = String(input)
      if (url.endsWith('/api/v1/status')) return json(apiStatus)
      if (url.endsWith('/api/v1/projects')) return json([])
      if (url.endsWith('/datasets/preview')) return json(samplePreview)
      if (url.endsWith('/datasets/dataset-1/intelligence')) return json(intelligenceResult)
      if (url.endsWith('/model-generator/train')) return json(trainingResult)
      if (url.endsWith('/models/model-1/predict')) return json({ model_id: 'model-1', model_name: 'Logistic regression', task: 'classification', prediction_count: 2, predictions: ['yes', 'no'], preview_limited: false })
      return json({ error: { message: 'Unexpected request' } }, 404)
    })
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    await screen.findByRole('heading', { name: /welcome, avery/i })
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
    expect(fetchMock.mock.calls.filter(([url]) => String(url).includes('/model-generator/')).every(([, init]) => new Headers(init?.headers).get('Authorization') === 'Bearer test-access-token')).toBe(true)
    fireEvent.change(screen.getByLabelText(/prediction csv/i), { target: { files: [new File(['age,renewed\n28,yes'], 'new.csv', { type: 'text/csv' })] } })
    fireEvent.click(screen.getByRole('button', { name: /run predictions/i }))
    expect(await screen.findByText(/2 predictions from logistic regression/i)).toBeInTheDocument()
  })

  it('signs out and shows a safe error when a model request has an expired session', async () => {
    authMocks.refreshSession.mockResolvedValue({ data: { session: null }, error: { code: 'refresh_token_not_found', message: 'private refresh failure' } })
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/api/v1/status')) return json(apiStatus)
      if (url.endsWith('/api/v1/projects')) return json([])
      return json({ error: { code: 'INVALID_TOKEN', message: 'Expired token' } }, 401)
    }))
    render(<App />)
    await screen.findByRole('heading', { name: /welcome, avery/i })
    fireEvent.click(screen.getByRole('button', { name: /ai model generator/i }))
    fireEvent.change(screen.getByLabelText(/dataset csv/i), { target: { files: [new File(['a,b\n1,2'], 'sample.csv', { type: 'text/csv' })] } })
    fireEvent.click(screen.getByRole('button', { name: /upload and preview/i }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/session expired/i)
    expect(screen.queryByText(/private refresh failure/i)).not.toBeInTheDocument()
    expect(authMocks.signOut).toHaveBeenCalled()
  })

  it('shows CSV validation errors returned by the API', async () => {
    authMocks.getSession.mockImplementation(async () => ({ data: { session }, error: null }))
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => String(input).endsWith('/api/v1/status')
      ? json(apiStatus)
      : String(input).endsWith('/api/v1/projects') ? json([])
      : json({ error: { code: 'INVALID_MODEL_INPUT', message: 'Target column has 3 missing values.' } }, 422))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    await screen.findByRole('heading', { name: /welcome, avery/i })
    fireEvent.click(screen.getByRole('button', { name: /ai model generator/i }))
    fireEvent.change(screen.getByLabelText(/dataset csv/i), { target: { files: [new File(['x,y'], 'data.csv', { type: 'text/csv' })] } })
    fireEvent.click(screen.getByRole('button', { name: /upload and preview/i }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/target column has 3 missing values/i)
    expect(screen.getByRole('button', { name: /train and compare baselines/i })).toBeDisabled()
  })

  it('shows structured failures when every candidate model fails', async () => {
    authMocks.getSession.mockImplementation(async () => ({ data: { session }, error: null }))
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/api/v1/status')) return json(apiStatus)
      if (url.endsWith('/api/v1/projects')) return json([])
      if (url.endsWith('/datasets/preview')) return json(samplePreview)
      return json({ error: {
        code: 'CANDIDATE_TRAINING_FAILED',
        message: 'No candidate model could train. Review the candidate failure details.',
        details: { candidate_failures: [{ name: 'Broken regressor', error: 'Candidate training failed; check feature values and preprocessing compatibility.' }] },
      } }, 422)
    })
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    await screen.findByRole('heading', { name: /welcome, avery/i })
    fireEvent.click(screen.getByRole('button', { name: /ai model generator/i }))
    fireEvent.change(screen.getByLabelText(/dataset csv/i), { target: { files: [new File(['feature,target\n1,2'], 'data.csv', { type: 'text/csv' })] } })
    fireEvent.click(screen.getByRole('button', { name: /upload and preview/i }))
    await screen.findByRole('heading', { name: /dataset preview/i })
    fireEvent.change(screen.getByLabelText(/target column/i), { target: { value: 'renewed' } })
    fireEvent.click(screen.getByRole('button', { name: /train and compare baselines/i }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/broken regressor: candidate training failed/i)
  })

  it('renders regression evaluation metrics without a confusion matrix', async () => {
    authMocks.getSession.mockImplementation(async () => ({ data: { session }, error: null }))
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/api/v1/status')) return json(apiStatus)
      if (url.endsWith('/api/v1/projects')) return json([])
      if (url.endsWith('/datasets/preview')) return json(samplePreview)
      if (url.endsWith('/datasets/dataset-1/intelligence')) return json(intelligenceResult)
      return json(regressionResult)
    })
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    await screen.findByRole('heading', { name: /welcome, avery/i })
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
    expect(screen.getAllByText('1.4142').length).toBeGreaterThan(0)
    expect(screen.getAllByText('0.9000').length).toBeGreaterThan(0)
    expect(screen.queryByRole('heading', { name: /confusion matrix/i })).not.toBeInTheDocument()
  })

})

describe('authentication and protected dashboard', () => {
  it('keeps dashboard pages protected when signed out', async () => {
    authMocks.getSession.mockImplementation(async () => ({ data: { session: null }, error: null }))
    render(<App />)
    expect(await screen.findByRole('heading', { name: /welcome back/i })).toBeInTheDocument()
    expect(screen.queryByRole('navigation', { name: /main navigation/i })).not.toBeInTheDocument()
  })

  it('offers sign-up and submits login through Supabase Auth', async () => {
    authMocks.getSession.mockImplementation(async () => ({ data: { session: null }, error: null }))
    render(<App />)
    await screen.findByRole('heading', { name: /welcome back/i })
    fireEvent.change(screen.getByLabelText(/email address/i), { target: { value: 'avery@example.test' } })
    fireEvent.change(screen.getByLabelText(/password/i), { target: { value: 'test-password' } })
    fireEvent.click(screen.getByRole('button', { name: /sign in/i }))
    await waitFor(() => expect(authMocks.signInWithPassword).toHaveBeenCalledWith({ email: 'avery@example.test', password: 'test-password' }))
    fireEvent.click(screen.getByRole('button', { name: /create an account/i }))
    expect(screen.getByRole('heading', { name: /create your account/i })).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText(/display name/i), { target: { value: 'Avery Example' } })
    fireEvent.change(screen.getByLabelText(/email address/i), { target: { value: 'avery@example.test' } })
    fireEvent.change(screen.getByLabelText(/password/i), { target: { value: 'test-password' } })
    fireEvent.click(screen.getByRole('button', { name: /create account/i }))
    await waitFor(() => expect(authMocks.signUp).toHaveBeenCalledWith(expect.objectContaining({ email: 'avery@example.test', password: 'test-password' })))
  })

  it('restores a session and shows the real account without placeholder data', async () => {
    authMocks.getSession.mockImplementation(async () => ({ data: { session }, error: null }))
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => String(input).includes('/api/v1/status')
      ? json({ service: 'test', api_version: 'v1', integrations: { supabase: 'configured', ai_generation: 'not_implemented' } })
      : json([])))
    render(<App />)
    expect(await screen.findByRole('heading', { name: /welcome, avery/i })).toBeInTheDocument()
    expect(screen.getByText('avery@example.test')).toBeInTheDocument()
    expect(screen.queryByText(/jordan davis|AI credits renew|0 \/ 100/i)).not.toBeInTheDocument()
    expect(screen.getByText(/no projects yet/i)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /sign out/i }))
    expect(await screen.findByRole('heading', { name: /welcome back/i })).toBeInTheDocument()
    expect(authMocks.signOut).toHaveBeenCalled()
  })
})

describe('persistent project workspace', () => {
  it('creates, edits and deletes projects through authenticated API requests', async () => {
    authMocks.getSession.mockImplementation(async () => ({ data: { session }, error: null }))
    const projects: Record<string, unknown>[] = []
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      if (url.endsWith('/api/v1/status')) return json({ service: 'test', api_version: 'v1', integrations: { supabase: 'configured', ai_generation: 'not_implemented' } })
      if (url.endsWith('/api/v1/projects') && method === 'GET') return json(projects)
      if (url.endsWith('/api/v1/projects') && method === 'POST') {
        const inputProject = JSON.parse(String(init?.body)) as Record<string, unknown>
        const project = { id: 'project-1', owner_id: 'user-1', ...inputProject, created_at: '2025-01-01T00:00:00Z', updated_at: '2025-01-01T00:00:00Z' }
        projects.push(project); return json(project, 201)
      }
      if (url.endsWith('/api/v1/projects/project-1') && method === 'GET') return json(projects[0] ?? {}, projects.length ? 200 : 404)
      if (url.endsWith('/api/v1/projects/project-1') && method === 'PUT') {
        const updated = { ...projects[0], ...JSON.parse(String(init?.body)), updated_at: '2025-02-01T00:00:00Z' }
        projects[0] = updated; return json(updated)
      }
      if (url.endsWith('/api/v1/projects/project-1') && method === 'DELETE') { projects.splice(0); return { ok: true, status: 204, json: async () => undefined } }
      return json({ error: { message: 'not found' } }, 404)
    })
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    await screen.findByRole('heading', { name: /welcome, avery/i })
    fireEvent.click(screen.getByRole('button', { name: /^projects$/i }))
    fireEvent.click(await screen.findByRole('button', { name: /new project/i }))
    fireEvent.change(screen.getByLabelText(/project name/i), { target: { value: 'My model project' } })
    fireEvent.change(screen.getByLabelText(/description/i), { target: { value: 'First project' } })
    fireEvent.click(screen.getByRole('button', { name: /create project/i }))
    expect(await screen.findByRole('heading', { name: 'My model project' })).toBeInTheDocument()
    expect(fetchMock.mock.calls.some(([url, init]) => String(url).includes('/api/v1/projects') && new Headers((init as RequestInit)?.headers).get('Authorization') === 'Bearer test-access-token')).toBe(true)

    fireEvent.click(screen.getByRole('button', { name: /my model project/i }))
    fireEvent.click(await screen.findByRole('button', { name: /edit project/i }))
    fireEvent.change(screen.getByLabelText('Project name'), { target: { value: 'Updated model project' } })
    fireEvent.click(screen.getByRole('button', { name: /save changes/i }))
    expect(await screen.findByRole('heading', { name: 'Updated model project' })).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /delete project/i }))
    fireEvent.click(screen.getByRole('button', { name: /confirm delete/i }))
    expect(await screen.findByText(/no projects yet/i)).toBeInTheDocument()
    expect(fetchMock.mock.calls.some(([url, init]) => String(url).includes('/project-1') && (init as RequestInit)?.method === 'DELETE')).toBe(true)
  })
})

describe('connected Model Analyzer', () => {
  it.each([
    ['classification', trainingResult, 'renewed'],
    ['regression', regressionResult, 'price'],
  ] as const)('retains the latest %s evaluation across navigation and clears it on account change', async (_task, result, target) => {
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/api/v1/status')) return json(apiStatus)
      if (url.endsWith('/api/v1/projects')) return json([])
      if (url.endsWith('/datasets/preview')) return json(samplePreview)
      if (url.endsWith('/intelligence')) return json(intelligenceResult)
      if (url.endsWith('/model-generator/train')) return json(result)
      return json({}, 404)
    }))
    render(<App />)
    await screen.findByRole('heading', { name: /welcome, avery/i })
    fireEvent.click(screen.getByRole('button', { name: /model analyzer/i }))
    expect(screen.getByText('No evaluation yet')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /open model generator/i }))
    fireEvent.change(screen.getByLabelText(/dataset csv/i), { target: { files: [new File(['x,y'], 'sample.csv')] } })
    fireEvent.click(screen.getByRole('button', { name: /upload and preview/i }))
    await screen.findByRole('heading', { name: /dataset preview/i })
    fireEvent.change(screen.getByLabelText(/target column/i), { target: { value: target === 'price' ? 'renewed' : target } })
    if (_task === 'regression') fireEvent.change(screen.getByLabelText(/task type/i), { target: { value: 'regression' } })
    fireEvent.click(screen.getByRole('button', { name: /train and compare baselines/i }))
    await screen.findByRole('heading', { name: new RegExp(result.model_name, 'i') })
    fireEvent.click(screen.getByRole('button', { name: /model analyzer/i }))
    expect(screen.getByRole('heading', { name: new RegExp(result.model_name, 'i') })).toBeInTheDocument()
    expect(screen.getByRole('row', { name: /dummy baseline/i })).toBeInTheDocument()
    expect(!!screen.queryByRole('heading', { name: /confusion matrix/i })).toBe(_task === 'classification')
    fireEvent.click(screen.getByRole('button', { name: /ai model generator/i }))
    fireEvent.click(screen.getByRole('button', { name: /model analyzer/i }))
    expect(screen.getByRole('heading', { name: new RegExp(result.model_name, 'i') })).toBeInTheDocument()
    const change = authMocks.onAuthStateChange.mock.calls[0][0] as (event: string, value: Session | null) => void
    const other = { ...session, access_token: 'other-token', user: { ...session.user, id: 'user-2', user_metadata: { display_name: 'Blair Example' } } } as Session
    act(() => change('SIGNED_IN', other))
    await screen.findByRole('heading', { name: /welcome, blair/i })
    fireEvent.click(screen.getByRole('button', { name: /model analyzer/i }))
    expect(screen.getByText('No evaluation yet')).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: new RegExp(result.model_name, 'i') })).not.toBeInTheDocument()
    act(() => change('SIGNED_OUT', null))
    act(() => change('SIGNED_IN', session))
    await screen.findByRole('heading', { name: /welcome, avery/i })
    fireEvent.click(screen.getByRole('button', { name: /model analyzer/i }))
    expect(screen.getByText('No evaluation yet')).toBeInTheDocument()
  })
})

function deferredTrainingResponse() {
  let resolve!: (value: ReturnType<typeof json>) => void
  let reject!: (reason: Error) => void
  const promise = new Promise<ReturnType<typeof json>>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise
    reject = rejectPromise
  })
  return { promise, resolve, reject }
}

function mockTrainingResponses(responses: ReturnType<typeof deferredTrainingResponse>[]) {
  let trainingCalls = 0
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input)
    if (url.endsWith('/api/v1/status')) return json(apiStatus)
    if (url.endsWith('/api/v1/projects')) return json([])
    if (url.endsWith('/datasets/preview')) return json(samplePreview)
    if (url.endsWith('/intelligence')) return json(intelligenceResult)
    if (url.endsWith('/model-generator/train')) {
      const response = responses[trainingCalls++]
      if (!response) throw new Error('Unexpected training request')
      return response.promise
    }
    return json({}, 404)
  }))
}

async function openGenerator() {
  fireEvent.click(screen.getByRole('button', { name: /ai model generator/i }))
  await screen.findByLabelText(/dataset csv/i)
}

async function uploadAndTrain(filename = 'sample.csv') {
  fireEvent.change(screen.getByLabelText(/dataset csv/i), { target: { files: [new File(['age,renewed\\n22,yes'], filename)] } })
  fireEvent.click(screen.getByRole('button', { name: /upload and preview/i }))
  await screen.findByRole('heading', { name: /dataset preview/i })
  fireEvent.change(screen.getByLabelText(/target column/i), { target: { value: 'renewed' } })
  fireEvent.click(screen.getByRole('button', { name: /train and compare baselines/i }))
  await waitFor(() => expect(screen.getByRole('button', { name: /working/i })).toBeDisabled())
}

async function expectEmptyAnalyzer() {
  fireEvent.click(screen.getByRole('button', { name: /model analyzer/i }))
  expect(screen.getByText('No evaluation yet')).toBeInTheDocument()
}

describe('training request invalidation', () => {
  it('ignores a success after Start over', async () => {
    const pending = deferredTrainingResponse()
    mockTrainingResponses([pending])
    render(<App />)
    await screen.findByRole('heading', { name: /welcome, avery/i })
    await openGenerator()
    await uploadAndTrain()
    fireEvent.click(screen.getByRole('button', { name: /start over/i }))
    await act(async () => { pending.resolve(json(trainingResult)); await pending.promise })
    expect(screen.queryByRole('heading', { name: /logistic regression/i })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: /upload and preview/i })).toBeDisabled()
    await expectEmptyAnalyzer()
  })

  it('ignores a failure after replacing the dataset', async () => {
    const pending = deferredTrainingResponse()
    mockTrainingResponses([pending])
    render(<App />)
    await screen.findByRole('heading', { name: /welcome, avery/i })
    await openGenerator()
    await uploadAndTrain()
    fireEvent.change(screen.getByLabelText(/dataset csv/i), { target: { files: [new File(['x,y'], 'replacement.csv')] } })
    await act(async () => { pending.reject(new Error('Obsolete training error')); await pending.promise.catch(() => {}) })
    expect(screen.queryByText('Obsolete training error')).not.toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: /logistic regression/i })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: /upload and preview/i })).toBeEnabled()
    await expectEmptyAnalyzer()
  })

  it('keeps the newer result when responses resolve out of order', async () => {
    const older = deferredTrainingResponse()
    const newer = deferredTrainingResponse()
    mockTrainingResponses([older, newer])
    render(<App />)
    await screen.findByRole('heading', { name: /welcome, avery/i })
    await openGenerator()
    await uploadAndTrain()
    fireEvent.click(screen.getByRole('button', { name: /start over/i }))
    await uploadAndTrain('second.csv')
    const latest = { ...trainingResult, model_id: 'newer', model_name: 'New classifier' }
    await act(async () => { newer.resolve(json(latest)); await newer.promise })
    expect(await screen.findByRole('heading', { name: /new classifier/i })).toBeInTheDocument()
    await act(async () => { older.resolve(json(trainingResult)); await older.promise })
    expect(screen.getByRole('heading', { name: /new classifier/i })).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: /logistic regression/i })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /model analyzer/i }))
    expect(screen.getByRole('heading', { name: /new classifier/i })).toBeInTheDocument()
  })

  it('ignores a failure after navigation without changing a newer request loading state', async () => {
    const older = deferredTrainingResponse()
    const newer = deferredTrainingResponse()
    mockTrainingResponses([older, newer])
    render(<App />)
    await screen.findByRole('heading', { name: /welcome, avery/i })
    await openGenerator()
    await uploadAndTrain()
    await expectEmptyAnalyzer()
    await openGenerator()
    await uploadAndTrain('second.csv')
    await act(async () => { older.reject(new Error('Obsolete failure')); await older.promise.catch(() => {}) })
    expect(screen.queryByText('Obsolete failure')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: /working/i })).toBeDisabled()
    await act(async () => { newer.resolve(json(regressionResult)); await newer.promise })
    expect(await screen.findByRole('heading', { name: /ridge regression/i })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /model analyzer/i }))
    expect(screen.getByRole('heading', { name: /ridge regression/i })).toBeInTheDocument()
  })

  it.each(['account change', 'sign-out'] as const)('ignores a pending result after %s', async (reason) => {
    const pending = deferredTrainingResponse()
    mockTrainingResponses([pending])
    render(<App />)
    await screen.findByRole('heading', { name: /welcome, avery/i })
    await openGenerator()
    await uploadAndTrain()
    const change = authMocks.onAuthStateChange.mock.calls[0][0] as (event: string, value: Session | null) => void
    if (reason === 'account change') {
      const other = { ...session, access_token: 'other-token', user: { ...session.user, id: 'user-2', user_metadata: { display_name: 'Blair Example' } } } as Session
      act(() => change('SIGNED_IN', other))
      await screen.findByRole('heading', { name: /welcome, blair/i })
    } else {
      act(() => change('SIGNED_OUT', null))
      await waitFor(() => expect(screen.queryByRole('button', { name: /ai model generator/i })).not.toBeInTheDocument())
      act(() => change('SIGNED_IN', session))
      await screen.findByRole('heading', { name: /welcome, avery/i })
    }
    await act(async () => { pending.resolve(json(trainingResult)); await pending.promise })
    await openGenerator()
    expect(screen.queryByRole('heading', { name: /logistic regression/i })).not.toBeInTheDocument()
    await expectEmptyAnalyzer()
  })
})

describe('Dataset Manager workspace', () => {
  function datasetApi(overrides: {
    preview?: (count: number) => ReturnType<typeof json> | Promise<ReturnType<typeof json>>
    intelligence?: (id: string, count: number) => ReturnType<typeof json> | Promise<ReturnType<typeof json>>
  } = {}) {
    let uploads = 0
    let analyses = 0
    return vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
      const url = String(input)
      if (url.endsWith('/api/v1/status')) return json(apiStatus)
      if (url.endsWith('/api/v1/projects')) return json([])
      if (url.endsWith('/datasets/preview')) {
        const count = ++uploads
        return overrides.preview?.(count) ?? json({ ...samplePreview, dataset_id: 'dataset-' + count, filename: 'data-' + count + '.csv' })
      }
      const match = url.match(/\/datasets\/([^/]+)\/intelligence$/)
      if (match) {
        const count = ++analyses
        return overrides.intelligence?.(match[1], count) ?? json({ ...intelligenceResult, dataset_id: match[1] })
      }
      if (url.endsWith('/model-generator/train')) return json(trainingResult)
      return json({}, 404)
    })
  }

  async function openManager() {
    await screen.findByRole('heading', { name: /welcome, avery/i })
    fireEvent.click(screen.getByRole('button', { name: /dataset manager/i }))
    await screen.findByRole('heading', { name: 'Dataset Manager' })
  }

  async function uploadFile(name: string) {
    fireEvent.change(screen.getByLabelText(/dataset csv/i), { target: { files: [new File(['age,renewed\\n22,yes'], name)] } })
    fireEvent.click(screen.getByRole('button', { name: /upload and preview/i }))
  }

  it('uploads, previews, lists and selects datasets with quality reports', async () => {
    vi.stubGlobal('fetch', datasetApi())
    render(<App />)
    await openManager()
    expect(screen.getByText(/no datasets yet/i)).toBeInTheDocument()
    await uploadFile('first.csv')
    expect(await screen.findByRole('heading', { name: 'Dataset preview' })).toBeInTheDocument()
    expect(await screen.findByRole('heading', { name: /quality and column profile/i })).toBeInTheDocument()
    await uploadFile('second.csv')
    expect(await screen.findByRole('heading', { name: 'data-2.csv' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /data-1.csv.*24 rows/i }))
    expect(screen.getByRole('heading', { name: 'data-1.csv' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: /column information/i })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /remove from session/i }))
    expect(screen.queryByRole('button', { name: /data-1.csv.*24 rows/i })).not.toBeInTheDocument()
  })

  it('retries a failed upload without requiring a new file', async () => {
    vi.stubGlobal('fetch', datasetApi({ preview: count => count === 1
      ? json({ error: { message: 'Upload unavailable' } }, 503)
      : json(samplePreview) }))
    render(<App />)
    await openManager()
    await uploadFile('sample.csv')
    expect(await screen.findByRole('alert')).toHaveTextContent('Upload unavailable')
    fireEvent.click(screen.getByRole('button', { name: /retry upload/i }))
    expect(await screen.findByRole('heading', { name: 'Dataset preview' })).toBeInTheDocument()
  })

  it('retries an intelligence failure', async () => {
    vi.stubGlobal('fetch', datasetApi({ intelligence: (id, count) => count === 1
      ? json({ error: { message: 'Analysis unavailable' } }, 503)
      : json({ ...intelligenceResult, dataset_id: id }) }))
    render(<App />)
    await openManager()
    await uploadFile('sample.csv')
    expect(await screen.findByRole('alert')).toHaveTextContent('Analysis unavailable')
    fireEvent.click(screen.getByRole('button', { name: /retry analysis/i }))
    expect(await screen.findByRole('heading', { name: /quality and column profile/i })).toBeInTheDocument()
  })

  it('marks expired datasets unavailable and directs the user to re-upload', async () => {
    vi.stubGlobal('fetch', datasetApi({ intelligence: () => json({ error: { code: 'MODEL_RESOURCE_UNAVAILABLE', message: 'Dataset unavailable' } }, 404) }))
    render(<App />)
    await openManager()
    await uploadFile('sample.csv')
    expect(await screen.findByText(/no longer available on the backend/i)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /use in model generator/i })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: /unavailable/i })).toBeInTheDocument()
  })

  it('reuses the selected dataset for training and the existing analyzer', async () => {
    const fetchMock = datasetApi()
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    await openManager()
    await uploadFile('sample.csv')
    await screen.findByRole('heading', { name: 'Dataset preview' })
    fireEvent.click(screen.getByRole('button', { name: /use in model generator/i }))
    expect(await screen.findByLabelText(/session dataset/i)).toHaveValue('dataset-1')
    fireEvent.change(screen.getByLabelText(/target column/i), { target: { value: 'renewed' } })
    fireEvent.click(screen.getByRole('button', { name: /train and compare baselines/i }))
    await screen.findByRole('heading', { name: /logistic regression/i })
    const call = fetchMock.mock.calls.find(([url]) => String(url).endsWith('/model-generator/train'))
    expect(JSON.parse(String(call?.[1]?.body))).toMatchObject({ dataset_id: 'dataset-1', target_column: 'renewed' })
    expect(fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/datasets/preview'))).toHaveLength(1)
    fireEvent.click(screen.getByRole('button', { name: /model analyzer/i }))
    expect(screen.getByRole('heading', { name: /logistic regression/i })).toBeInTheDocument()
  })

  it('includes uploads from the generator in the manager catalog', async () => {
    vi.stubGlobal('fetch', datasetApi())
    render(<App />)
    await screen.findByRole('heading', { name: /welcome, avery/i })
    await openGenerator()
    fireEvent.change(screen.getByLabelText(/dataset csv/i), { target: { files: [new File(['a,b'], 'sample.csv')] } })
    fireEvent.click(screen.getByRole('button', { name: /upload and preview/i }))
    await screen.findByRole('heading', { name: 'Dataset preview' })
    fireEvent.click(screen.getByRole('button', { name: /dataset manager/i }))
    expect(await screen.findByRole('heading', { name: 'data-1.csv' })).toBeInTheDocument()
  })

  it.each(['account change', 'sign-out'] as const)('clears catalog on %s', async reason => {
    vi.stubGlobal('fetch', datasetApi())
    render(<App />)
    await openManager()
    await uploadFile('sample.csv')
    await screen.findByRole('heading', { name: 'Dataset preview' })
    const change = authMocks.onAuthStateChange.mock.calls[0][0] as (event: string, value: Session | null) => void
    if (reason === 'account change') {
      const other = { ...session, access_token: 'other-token', user: { ...session.user, id: 'user-2', user_metadata: { display_name: 'Blair Example' } } } as Session
      act(() => change('SIGNED_IN', other))
      await screen.findByRole('heading', { name: /welcome, blair/i })
    } else {
      act(() => change('SIGNED_OUT', null))
      await waitFor(() => expect(screen.queryByRole('button', { name: /dataset manager/i })).not.toBeInTheDocument())
      act(() => change('SIGNED_IN', session))
      await screen.findByRole('heading', { name: /welcome, avery/i })
    }
    fireEvent.click(screen.getByRole('button', { name: /dataset manager/i }))
    expect(screen.getByText(/no datasets yet/i)).toBeInTheDocument()
  })

  it('ignores an older upload after file replacement and a newer upload', async () => {
    const older = deferredTrainingResponse()
    const newer = deferredTrainingResponse()
    vi.stubGlobal('fetch', datasetApi({ preview: count => count === 1 ? older.promise : newer.promise }))
    render(<App />)
    await openManager()
    await uploadFile('old.csv')
    expect(screen.getByRole('button', { name: /uploading/i })).toBeDisabled()
    await uploadFile('new.csv')
    await act(async () => { newer.resolve(json({ ...samplePreview, dataset_id: 'new', filename: 'new.csv' })); await newer.promise })
    expect(await screen.findByRole('heading', { name: 'new.csv' })).toBeInTheDocument()
    await act(async () => { older.resolve(json({ ...samplePreview, dataset_id: 'old', filename: 'old.csv' })); await older.promise })
    expect(screen.queryByRole('heading', { name: 'old.csv' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /old.csv/i })).not.toBeInTheDocument()
  })

  it('ignores an upload that resolves after an account switch', async () => {
    const pending = deferredTrainingResponse()
    vi.stubGlobal('fetch', datasetApi({ preview: () => pending.promise }))
    render(<App />)
    await openManager()
    await uploadFile('private.csv')
    const change = authMocks.onAuthStateChange.mock.calls[0][0] as (event: string, value: Session | null) => void
    const other = { ...session, access_token: 'other-token', user: { ...session.user, id: 'user-2', user_metadata: { display_name: 'Blair Example' } } } as Session
    act(() => change('SIGNED_IN', other))
    await screen.findByRole('heading', { name: /welcome, blair/i })
    await act(async () => { pending.resolve(json(samplePreview)); await pending.promise })
    fireEvent.click(screen.getByRole('button', { name: /dataset manager/i }))
    expect(screen.getByText(/no datasets yet/i)).toBeInTheDocument()
  })
  it('preserves a newer selection while an upload is pending', async () => {
    const pending = deferredTrainingResponse()
    vi.stubGlobal('fetch', datasetApi({ preview: count => count === 1 ? json(samplePreview) : pending.promise }))
    render(<App />)
    await openManager()
    await uploadFile('sample.csv')
    await screen.findByRole('heading', { name: 'Dataset preview' })
    await uploadFile('new.csv')
    fireEvent.click(screen.getByRole('button', { name: /sample.csv.*24 rows/i }))
    await act(async () => { pending.resolve(json({ ...samplePreview, dataset_id: 'new', filename: 'new.csv' })); await pending.promise })
    expect(screen.getByRole('heading', { name: 'sample.csv' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /new.csv.*24 rows/i })).toBeInTheDocument()
  })

  it('marks a dataset unavailable if training discovers it expired', async () => {
    const base = datasetApi()
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).endsWith('/model-generator/train')) {
        return json({ error: { code: 'MODEL_RESOURCE_UNAVAILABLE', message: 'Dataset expired' } }, 404)
      }
      return base(input, init)
    }))
    render(<App />)
    await openManager()
    await uploadFile('sample.csv')
    await screen.findByRole('heading', { name: 'Dataset preview' })
    fireEvent.click(screen.getByRole('button', { name: /use in model generator/i }))
    fireEvent.change(screen.getByLabelText(/target column/i), { target: { value: 'renewed' } })
    fireEvent.click(screen.getByRole('button', { name: /train and compare baselines/i }))
    expect(await screen.findByText(/no longer available. upload/i)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /train and compare baselines/i })).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: /dataset manager/i }))
    expect(screen.getByText(/no longer available on the backend/i)).toBeInTheDocument()
  })

})
