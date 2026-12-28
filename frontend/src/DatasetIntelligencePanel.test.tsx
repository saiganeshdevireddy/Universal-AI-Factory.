import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import { DatasetIntelligencePanel } from './DatasetIntelligencePanel'
import { getDatasetIntelligence, type DatasetIntelligence } from './lib/api'

vi.mock('./lib/api', () => ({ getDatasetIntelligence: vi.fn(), isDatasetUnavailable: () => false }))

afterEach(() => { cleanup(); vi.resetAllMocks() })

const report = (datasetId: string, filename: string): DatasetIntelligence => ({
  dataset_id: datasetId,
  filename,
  row_count: 12,
  column_count: 2,
  quality: { duplicate_rows: 1, missing_cells: 2, total_cells: 24, complete_rows: 10, missing_percent: 8.3333 },
  columns: [
    { name: 'value', dtype: 'float64', inferred_type: 'numeric', missing_count: 0, missing_percent: 0, distinct_count: 11, distinct_percent: 91.6667, is_constant: false, non_finite_count: 0, numeric_summary: { min: 1, max: 100, mean: 12, median: 5, std: 20, q1: 2, q3: 8, outlier_count: 1 }, categorical_summary: null, datetime_summary: null, text_summary: null },
    { name: 'group', dtype: 'object', inferred_type: 'categorical', missing_count: 2, missing_percent: 16.6667, distinct_count: 2, distinct_percent: 20, is_constant: false, non_finite_count: 0, numeric_summary: null, categorical_summary: { top_values: [{ value: 'red', category_id: 0, value_truncated: false, count: 6, percent: 60 }] }, datetime_summary: null, text_summary: null },
  ],
  warnings: [{ code: 'DUPLICATE_ROWS', severity: 'info', message: '1 duplicate row(s) were found.', columns: [] }],
})

describe('DatasetIntelligencePanel', () => {
  it('shows a loading state while analysis is pending', () => {
    vi.mocked(getDatasetIntelligence).mockReturnValue(new Promise(() => {}))
    render(<DatasetIntelligencePanel datasetId="dataset-a" accessToken="test-token" />)
    expect(screen.getByRole('status')).toHaveTextContent(/analyzing dataset/i)
  })

  it('renders the successful profile and actionable warnings', async () => {
    vi.mocked(getDatasetIntelligence).mockResolvedValue(report('dataset-a', 'sample.csv'))
    render(<DatasetIntelligencePanel datasetId="dataset-a" accessToken="test-token" />)
    expect(await screen.findByRole('heading', { name: /quality and column profile/i })).toBeInTheDocument()
    expect(screen.getByText(/1 duplicate row\(s\) were found/i)).toBeInTheDocument()
    expect(screen.getByText(/median 5 · max 100 · 1 IQR outliers/i)).toBeInTheDocument()
    expect(screen.getByText(/red \(6\)/i)).toBeInTheDocument()
  })

  it('renders API errors with a retry action', async () => {
    vi.mocked(getDatasetIntelligence).mockRejectedValue(new Error('Dataset expired. Upload it again.'))
    render(<DatasetIntelligencePanel datasetId="expired" accessToken="test-token" />)
    expect(await screen.findByRole('alert')).toHaveTextContent(/dataset expired/i)
    expect(screen.getByRole('button', { name: /retry analysis/i })).toBeInTheDocument()
  })

  it('distinguishes separate long category values with the same visible prefix', async () => {
    const longPrefix = 'x'.repeat(120)
    const longReport = report('dataset-a', 'sample.csv')
    longReport.columns[1].categorical_summary = { top_values: [
      { value: longPrefix, category_id: 8, value_truncated: true, count: 1, percent: 10 },
      { value: longPrefix, category_id: 9, value_truncated: true, count: 1, percent: 10 },
    ] }
    vi.mocked(getDatasetIntelligence).mockResolvedValue(longReport)
    render(<DatasetIntelligencePanel datasetId="dataset-a" accessToken="test-token" />)
    expect(await screen.findByText(new RegExp(`${longPrefix}… \\[category 8\\] \\(1\\)`))).toBeInTheDocument()
    expect(screen.getByText(new RegExp(`${longPrefix}… \\[category 9\\] \\(1\\)`))).toBeInTheDocument()
  })

  it('does not display a stale report when the dataset changes before the first request resolves', async () => {
    let resolveFirst!: (value: DatasetIntelligence) => void
    const first = new Promise<DatasetIntelligence>(resolve => { resolveFirst = resolve })
    vi.mocked(getDatasetIntelligence)
      .mockReturnValueOnce(first)
      .mockResolvedValueOnce(report('dataset-b', 'second.csv'))

    const view = render(<DatasetIntelligencePanel datasetId="dataset-a" accessToken="test-token" />)
    view.rerender(<DatasetIntelligencePanel datasetId="dataset-b" accessToken="test-token" />)
    expect(await screen.findByText(/second\.csv/i)).toBeInTheDocument()
    resolveFirst(report('dataset-a', 'first.csv'))
    await Promise.resolve()
    expect(screen.queryByText(/first\.csv/i)).not.toBeInTheDocument()
    expect(screen.getByText(/second\.csv/i)).toBeInTheDocument()
    expect(vi.mocked(getDatasetIntelligence).mock.calls[0][2]?.aborted).toBe(true)
  })
})
