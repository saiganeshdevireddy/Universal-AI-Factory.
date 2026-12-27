import { useEffect, useState } from 'react'
import { AlertCircle, BarChart3, RefreshCw } from 'lucide-react'
import { getDatasetIntelligence, isDatasetUnavailable, type DatasetIntelligence } from './lib/api'

type PanelState =
  | { datasetId: string; status: 'loading' }
  | { datasetId: string; status: 'error'; message: string }
  | { datasetId: string; status: 'success'; report: DatasetIntelligence }

export function DatasetIntelligencePanel({ datasetId, accessToken, onUnavailable }: { datasetId: string; accessToken: string; onUnavailable?: (id: string) => void }) {
  const [attempt, setAttempt] = useState(0)
  const [state, setState] = useState<PanelState>({ datasetId, status: 'loading' })

  useEffect(() => {
    const controller = new AbortController()
    let active = true
    setState({ datasetId, status: 'loading' })
    getDatasetIntelligence(datasetId, accessToken, controller.signal)
      .then(report => { if (active) setState({ datasetId, status: 'success', report }) })
      .catch(cause => {
        if (active && !controller.signal.aborted) {
          if (isDatasetUnavailable(cause)) onUnavailable?.(datasetId)
          setState({ datasetId, status: 'error', message: cause instanceof Error ? cause.message : 'Dataset analysis failed.' })
        }
      })
    return () => { active = false; controller.abort() }
  }, [datasetId, accessToken, attempt, onUnavailable])

  const current = state.datasetId === datasetId ? state : { datasetId, status: 'loading' as const }
  if (current.status === 'loading') {
    return <section className="panel dataset-intelligence" aria-busy="true" role="status"><div className="panel-heading"><div><div className="eyebrow">DATASET INTELLIGENCE</div><h2>Analyzing dataset…</h2><p>Calculating quality and column summaries from the cached CSV.</p></div><BarChart3 size={20}/></div></section>
  }
  if (current.status === 'error') {
    return <section className="panel dataset-intelligence"><div className="notice error-notice" role="alert"><AlertCircle size={16}/><span>{current.message}</span></div><button className="secondary-button" onClick={() => setAttempt(value => value + 1)}><RefreshCw size={14}/> Retry analysis</button></section>
  }

  const { report } = current
  return <section className="panel dataset-intelligence">
    <div className="panel-heading"><div><div className="eyebrow">DATASET INTELLIGENCE</div><h2>Quality and column profile</h2><p>{report.filename} · {report.row_count.toLocaleString()} rows · {report.column_count} columns</p></div><BarChart3 size={20}/></div>
    <div className="intelligence-summary" aria-label="Dataset quality summary">
      <span><strong>{report.quality.duplicate_rows.toLocaleString()}</strong> duplicate rows</span>
      <span><strong>{report.quality.missing_cells.toLocaleString()}</strong> missing cells ({report.quality.missing_percent.toFixed(1)}%)</span>
      <span><strong>{report.quality.complete_rows.toLocaleString()}</strong> complete rows</span>
    </div>
    {report.warnings.length > 0 && <div className="notice intelligence-warnings" role="status"><AlertCircle size={16}/><div><strong>Actionable findings</strong><ul>{report.warnings.map((warning, index) => <li key={`${warning.code}-${index}`}><strong>{warning.code}:</strong> {warning.message}</li>)}</ul></div></div>}
    <div className="table-scroll"><table className="intelligence-table"><thead><tr><th>Column</th><th>Detected type</th><th>Missing</th><th>Distinct</th><th>Summary</th></tr></thead><tbody>
      {report.columns.map(column => {
        const summary = column.numeric_summary
          ? `min ${formatNumber(column.numeric_summary.min)} · median ${formatNumber(column.numeric_summary.median)} · max ${formatNumber(column.numeric_summary.max)} · ${column.numeric_summary.outlier_count} IQR outliers`
          : column.datetime_summary
            ? `${column.datetime_summary.earliest} to ${column.datetime_summary.latest}`
            : column.text_summary
              ? `median length ${column.text_summary.median_length.toFixed(0)} characters`
              : column.categorical_summary?.top_values.map(item => `${item.value}${item.value_truncated ? `… [category ${item.category_id}]` : ''} (${item.count})`).join(', ') || '—'
        return <tr key={column.name}><th>{column.name}{column.is_constant && <small>Constant</small>}</th><td>{column.inferred_type}</td><td>{column.missing_count.toLocaleString()} ({column.missing_percent.toFixed(1)}%)</td><td>{column.distinct_count.toLocaleString()}</td><td>{summary}{column.non_finite_count > 0 && <small>{column.non_finite_count} non-finite numeric values excluded</small>}</td></tr>
      })}
      {report.columns.length === 0 && <tr><td colSpan={5}>No columns are available to profile.</td></tr>}
    </tbody></table></div>
  </section>
}

function formatNumber(value: number): string {
  return Number.isFinite(value) ? Number(value.toPrecision(5)).toString() : '—'
}
