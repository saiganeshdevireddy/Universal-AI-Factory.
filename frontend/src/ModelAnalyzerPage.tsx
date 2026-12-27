import type { ReactNode } from 'react'
import { BrainCircuit } from 'lucide-react'
import type { ClassificationMetrics, TrainingResult } from './lib/api'

export function ModelAnalyzerPage({ training, onGenerate }: { training: TrainingResult | null; onGenerate: () => void }) {
  return <>
    <div className="welcome-row"><div><div className="eyebrow">MODEL EVALUATION</div><h1>Model Analyzer</h1><p>Inspect the latest completed tabular training run in this session.</p></div></div>
    {training ? <section className="panel training-result"><ModelEvaluationReport training={training}/></section> :
      <section className="panel empty-state-block"><BrainCircuit size={23}/><strong>No evaluation yet</strong><p>Train a model in the generator to view its held-out evaluation here.</p><button className="primary-button" onClick={onGenerate}>Open model generator</button></section>}
  </>
}

function metricLabel(metric: string, task: TrainingResult['task']) {
  if (task === 'classification') {
    if (metric === 'precision') return 'Macro Precision'
    if (metric === 'recall') return 'Macro Recall'
    if (metric === 'f1_score') return 'Macro F1'
  }
  return metric.replace(/_/g, ' ')
}

export function ModelEvaluationReport({ training, actions }: { training: TrainingResult; actions?: ReactNode }) {
  const evaluationColumns = training.task === 'classification' ? ['accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1_score'] : ['mae', 'mse', 'rmse', 'r2']
  const classificationMetrics = training.task === 'classification' && isClassificationMetrics(training.evaluation_metrics) ? training.evaluation_metrics : null
  return <>
    <div className="panel-heading"><div><div className="eyebrow">HELD-OUT EVALUATION</div><h2>{training.model_name} <span className="model-task-badge">{training.task}</span></h2><p>{training.train_rows.toLocaleString()} train rows · {training.test_rows.toLocaleString()} test rows · target: {training.target_column}</p></div>{actions}</div>
    <p className="result-note">{training.note}</p>
    {training.warning && <div className="notice error-notice" role="alert">{training.warning}</div>}
    <h3>Selected model metrics</h3>
    <dl className="evaluation-metrics">{evaluationColumns.map(metric => <div key={metric}><dt>{metricLabel(metric, training.task)}</dt><dd>{formatMetric(getMetric(training.evaluation_metrics, metric))}</dd></div>)}</dl>
    <h3>Candidate comparison</h3>
    <p>Selection uses {training.selection_metric.replace(/_/g, ' ')} across {training.cross_validation_folds} training-only folds. Evaluation metrics below use the same held-out split for each successful candidate.</p>
    <div className="table-scroll"><table className="metrics-table"><thead><tr><th>Candidate</th><th>CV selection score</th>{evaluationColumns.map(metric => <th key={metric}>{metricLabel(metric, training.task)}</th>)}<th>Status</th></tr></thead><tbody>
      {training.comparison.map(candidate => <tr className={candidate.name === training.model_name ? 'best-row' : ''} key={candidate.name}><td>{candidate.name}{candidate.name === training.model_name && <span className="best-badge">Selected</span>}</td><td>{formatMetric(candidate.metrics[training.selection_metric])}</td>{evaluationColumns.map(metric => <td key={metric}>{formatMetric(getMetric(candidate.evaluation_metrics, metric))}</td>)}<td>{candidate.status === 'failed' ? candidate.error ?? 'Training failed' : candidate.evaluation_error ? `Evaluation failed: ${candidate.evaluation_error}` : 'Evaluated'}</td></tr>)}
      <tr className="dummy-row"><td>Dummy baseline</td><td>—</td>{evaluationColumns.map(metric => <td key={metric}>{formatMetric(getMetric(training.dummy_evaluation_metrics, metric))}</td>)}<td>Baseline</td></tr>
    </tbody></table></div>
    {training.candidate_failures.length > 0 && <div className="notice error-notice" role="status"><div><strong>Candidate training issues</strong><ul>{training.candidate_failures.map(failure => <li key={failure.name}><strong>{failure.name}:</strong> {failure.error}</li>)}</ul></div></div>}
    {classificationMetrics && <div className="test-predictions"><div className="subsection-heading"><h3>Selected model confusion matrix</h3><span>Rows: actual · columns: predicted</span></div><div className="table-scroll"><table><thead><tr><th>Actual / predicted</th>{classificationMetrics.class_labels.map((label, index) => <th key={index}>{String(label)}</th>)}</tr></thead><tbody>{classificationMetrics.confusion_matrix.map((row, rowIndex) => <tr key={rowIndex}><th>{String(classificationMetrics.class_labels[rowIndex])}</th>{row.map((count, columnIndex) => <td key={columnIndex}>{count}</td>)}</tr>)}</tbody></table></div></div>}
    <div className="test-predictions"><div className="subsection-heading"><h3>Held-out test predictions</h3><span>Showing {training.test_prediction_preview.length} of {training.test_rows} rows</span></div><div className="table-scroll"><table><thead><tr><th>Row</th><th>Actual</th><th>Predicted</th></tr></thead><tbody>{training.test_prediction_preview.map((row, index) => <tr key={index}><td>{index + 1}</td><td>{String(row.actual)}</td><td>{String(row.predicted)}</td></tr>)}</tbody></table></div></div>
  </>
}

function formatMetric(value: number | undefined) {
  return value === undefined || !Number.isFinite(value) ? '—' : value.toFixed(4)
}

function getMetric(metrics: TrainingResult['evaluation_metrics'] | null, name: string): number | undefined {
  if (!metrics) return undefined
  const value = (metrics as unknown as Record<string, unknown>)[name]
  return typeof value === 'number' ? value : undefined
}

function isClassificationMetrics(metrics: TrainingResult['evaluation_metrics']): metrics is ClassificationMetrics {
  return 'confusion_matrix' in metrics
}
