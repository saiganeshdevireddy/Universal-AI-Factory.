import { useState, type ChangeEvent, type FormEvent } from 'react'
import { AlertCircle, BrainCircuit, CheckCircle2, Download, FileSpreadsheet, Play, RotateCcw, Upload } from 'lucide-react'
import { downloadGeneratedModel, modelGeneratorBaseUrl, predictWithGeneratedModel, previewDataset, trainTabularModel, type DatasetPreview, type PredictionResult, type TrainingResult } from './lib/api'

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024

export function ModelGeneratorPage() {
  const [file, setFile] = useState<File | null>(null)
  const [dataset, setDataset] = useState<DatasetPreview | null>(null)
  const [target, setTarget] = useState('')
  const [task, setTask] = useState<'classification' | 'regression'>('classification')
  const [training, setTraining] = useState<TrainingResult | null>(null)
  const [predictionFile, setPredictionFile] = useState<File | null>(null)
  const [prediction, setPrediction] = useState<PredictionResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')

  function onFileChange(event: ChangeEvent<HTMLInputElement>) {
    const next = event.target.files?.[0] ?? null
    setFile(next); setDataset(null); setTraining(null); setPrediction(null); setPredictionFile(null); setError(''); setMessage('')
    if (next && next.size > MAX_UPLOAD_BYTES) setError('CSV exceeds the 10 MB upload limit.')
    else if (next && !next.name.toLowerCase().endsWith('.csv')) setError('Choose a file with a .csv extension.')
  }

  async function upload(event: FormEvent) {
    event.preventDefault()
    if (!file) return
    setBusy(true); setError(''); setMessage('')
    try {
      const result = await previewDataset(file)
      setDataset(result); setTarget(''); setTraining(null); setPrediction(null)
      setMessage(`Preview ready: ${result.row_count.toLocaleString()} rows and ${result.columns.length} columns.`)
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'CSV could not be previewed.') }
    finally { setBusy(false) }
  }

  async function train(event: FormEvent) {
    event.preventDefault()
    if (!dataset || !target) return
    setBusy(true); setError(''); setMessage('')
    try { setTraining(await trainTabularModel(dataset.dataset_id, target, task)); setPrediction(null) }
    catch (cause) { setError(cause instanceof Error ? cause.message : 'Training failed.') }
    finally { setBusy(false) }
  }

  async function downloadModel() {
    if (!training) return
    setBusy(true); setError('')
    try {
      const blob = await downloadGeneratedModel(training.model_id)
      const objectUrl = URL.createObjectURL(blob)
      const link = document.createElement('a'); link.href = objectUrl; link.download = `uaf-model-${training.model_id}.joblib`; link.click()
      URL.revokeObjectURL(objectUrl)
      setMessage('Generated model download started.')
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Model download failed.') }
    finally { setBusy(false) }
  }

  async function predict(event: FormEvent) {
    event.preventDefault()
    if (!training || !predictionFile) return
    setBusy(true); setError(''); setMessage('')
    try { setPrediction(await predictWithGeneratedModel(training.model_id, predictionFile)) }
    catch (cause) { setError(cause instanceof Error ? cause.message : 'Prediction failed.') }
    finally { setBusy(false) }
  }

  function reset() {
    setFile(null); setDataset(null); setTarget(''); setTraining(null); setPredictionFile(null); setPrediction(null); setError(''); setMessage('')
  }

  return <>
    <div className="welcome-row"><div><div className="eyebrow">LOCAL TABULAR WORKFLOW</div><h1>AI Model Generator</h1><p>Train and evaluate a small supervised model from your own CSV data.</p></div><button className="secondary-button" onClick={reset}><RotateCcw size={15}/> Start over</button></div>
    <div className="local-model-notice"><BrainCircuit size={18}/><div><strong>Local baseline training</strong><p>Data and generated models stay in backend memory. The latest 3 datasets and 3 models are kept; models disappear when the backend restarts or the model cache fills. Download a model to keep a copy. This app never loads uploaded model files.</p></div></div>
    {error && <div className="notice error-notice" role="alert"><AlertCircle size={16}/><span>{error}</span></div>}
    {message && <div className="notice model-success" role="status"><CheckCircle2 size={16}/><span>{message}</span></div>}
    <div className="model-steps">
      <section className="panel model-panel"><div className="model-step-heading"><span className="step-number">1</span><div><h2>Upload a CSV</h2><p>10 MB max · 50,000 rows max · 100 columns max</p></div></div><form onSubmit={upload}><label className="upload-drop"><FileSpreadsheet size={23}/><strong>{file?.name ?? 'Choose a CSV file'}</strong><small>{file ? `${(file.size / 1024).toFixed(1)} KB` : 'CSV encoded as UTF-8'}</small><input aria-label="Dataset CSV" type="file" accept=".csv,text/csv" onChange={onFileChange}/></label><div className="model-form-actions"><button className="primary-button" type="submit" disabled={!file || busy || (!!file && (file.size > MAX_UPLOAD_BYTES || !file.name.toLowerCase().endsWith('.csv')))}><Upload size={15}/>{busy && !dataset ? 'Reading CSV…' : 'Upload and preview'}</button><a className="sample-link" href={`${modelGeneratorBaseUrl}/sample`} download>Download small synthetic sample CSV</a></div></form>{dataset && <div className="dataset-preview"><div className="preview-heading"><div><h3>Dataset preview</h3><p>{dataset.row_count.toLocaleString()} rows · {dataset.columns.length} columns · {dataset.filename}</p></div><span className="preview-badge">In memory</span></div><div className="table-scroll"><table><thead><tr>{dataset.columns.map(column => <th key={column.name}>{column.name}<small>{column.dtype}</small></th>)}</tr></thead><tbody>{dataset.preview_rows.map((row, index) => <tr key={index}>{dataset.columns.map(column => <td key={column.name}>{String(row[column.name] ?? '—')}</td>)}</tr>)}</tbody></table></div></div>}</section>
      <section className={`panel model-panel ${!dataset ? 'panel-disabled' : ''}`}><div className="model-step-heading"><span className="step-number">2</span><div><h2>Choose a target and task</h2><p>Preprocessing is fitted on training rows only.</p></div></div><form className="model-setup-form" onSubmit={train}><label>Target column<select value={target} onChange={event => setTarget(event.target.value)} disabled={!dataset || busy}><option value="">Select a target column</option>{dataset?.columns.map(column => <option key={column.name} value={column.name}>{column.name} ({column.dtype}) · {column.missing_values} missing</option>)}</select></label><label>Task type<select value={task} onChange={event => setTask(event.target.value as 'classification' | 'regression')} disabled={!dataset || busy}><option value="classification">Classification</option><option value="regression">Regression</option></select></label><div className="model-help">Missing target values, fewer than 10 rows, a single class, or a class with fewer than 5 examples are rejected with an explanation.</div><button className="primary-button" type="submit" disabled={!dataset || !target || busy}><Play size={15}/>{busy && dataset ? 'Working…' : 'Train and compare baselines'}</button></form></section>
    </div>
    {training && <section className="panel training-result"><div className="panel-heading"><div><div className="eyebrow">HELD-OUT EVALUATION</div><h2>{training.model_name} <span className="model-task-badge">{training.task}</span></h2><p>{training.train_rows.toLocaleString()} train rows · {training.test_rows.toLocaleString()} test rows · target: {training.target_column}</p></div><button className="primary-button" disabled={busy} onClick={() => void downloadModel()}><Download size={15}/> Download best model</button></div><p className="result-note">{training.note}</p>{training.warning && <div className="notice error-notice" role="alert"><AlertCircle size={16}/><span>{training.warning}</span></div>}<p>Candidate selection uses {training.cross_validation_folds}-fold cross-validation on training data only. The test set reports the selected model and dummy baseline.</p><div className="table-scroll"><table className="metrics-table"><thead><tr><th>Model</th>{Object.keys(training.selection_metrics).map(metric => <th key={metric}>{metric.replace(/_/g, ' ')}</th>)}</tr></thead><tbody>{training.comparison.map(row => <tr className={row.name === 'Dummy baseline' ? 'dummy-row' : row.name === training.model_name ? 'best-row' : ''} key={row.name}><td>{row.name}{row.name === training.model_name && <span className="best-badge">Best</span>}</td>{Object.keys(training.selection_metrics).map(metric => <td key={metric}>{formatMetric(row.metrics[metric])}</td>)}</tr>)}</tbody></table></div>{training.candidate_failures.length > 0 && <div className="notice error-notice" role="status"><AlertCircle size={16}/><div><strong>Candidate training issues</strong><ul>{training.candidate_failures.map(failure => <li key={failure.name}><strong>{failure.name}:</strong> {failure.error}</li>)}</ul></div></div>}<h3>Held-out test metrics (used once)</h3><div className="table-scroll"><table className="metrics-table"><thead><tr><th>Model</th>{Object.keys(training.best_metrics).map(metric => <th key={metric}>{metric.replace(/_/g, ' ')}</th>)}</tr></thead><tbody>{([[training.model_name, training.best_metrics], ['Dummy baseline', training.dummy_metrics]] as [string, Record<string, number>][]).map(([name, metrics]) => <tr key={String(name)}><td>{name}</td>{Object.keys(training.best_metrics).map(metric => <td key={metric}>{formatMetric((metrics as Record<string, number>)[metric])}</td>)}</tr>)}</tbody></table></div><div className="test-predictions"><div className="subsection-heading"><h3>Held-out test predictions</h3><span>Showing {training.test_prediction_preview.length} of {training.test_rows} rows</span></div><div className="table-scroll"><table><thead><tr><th>Row</th><th>Actual</th><th>Predicted</th></tr></thead><tbody>{training.test_prediction_preview.map((row, index) => <tr key={index}><td>{index + 1}</td><td>{String(row.actual)}</td><td>{String(row.predicted)}</td></tr>)}</tbody></table></div></div><form className="predict-form" onSubmit={predict}><div><h3>Test predictions on another CSV</h3><p>Use the generated in-memory model and provide all training feature columns.</p></div><label className="prediction-file">{predictionFile?.name ?? 'Choose prediction CSV'}<input aria-label="Prediction CSV" type="file" accept=".csv,text/csv" onChange={event => { setPredictionFile(event.target.files?.[0] ?? null); setPrediction(null); setError('') }}/></label><button className="secondary-button" type="submit" disabled={!predictionFile || busy}>{busy ? 'Predicting…' : 'Run predictions'}</button></form>{prediction && <div className="prediction-output" role="status"><strong>{prediction.prediction_count.toLocaleString()} predictions from {prediction.model_name}</strong><p>{prediction.predictions.slice(0, 12).map(value => String(value)).join(' · ')}{prediction.prediction_count > 12 ? ' · …' : ''}</p>{prediction.preview_limited && <small>Only the first 100 predictions are shown.</small>}</div>}</section>}
  </>
}

function formatMetric(value: number | undefined) {
  if (value === undefined || !Number.isFinite(value)) return '—'
  return value.toFixed(4)
}
