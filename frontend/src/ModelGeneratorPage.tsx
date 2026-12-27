import { useLayoutEffect, useRef, useState, type ChangeEvent, type FormEvent, type MutableRefObject } from 'react'
import { AlertCircle, BrainCircuit, CheckCircle2, Download, FileSpreadsheet, Play, RotateCcw, Upload } from 'lucide-react'
import { DatasetIntelligencePanel } from './DatasetIntelligencePanel'
import { DatasetPreviewTable } from './DatasetPreviewTable'
import { type SessionDataset } from './lib/datasetCatalog'
import { ModelEvaluationReport } from './ModelAnalyzerPage'
import { isDatasetUnavailable, downloadGeneratedModel, downloadSampleCsv, predictWithGeneratedModel, previewDataset, trainTabularModel, type DatasetPreview, type PredictionResult, type TrainingResult } from './lib/api'

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024

type Props = {
  accessToken: string
  onTrainingComplete: (result: TrainingResult) => void
  trainingGeneration: MutableRefObject<number>
  datasets: SessionDataset[]
  initialDatasetId: string | null
  onUploaded: (preview: DatasetPreview) => void
  onUnavailable: (id: string) => void
}

export function ModelGeneratorPage({ accessToken, onTrainingComplete, trainingGeneration, datasets, initialDatasetId, onUploaded, onUnavailable }: Props) {
  const activeTraining = useRef<number | null>(null)
  const fileInput = useRef<HTMLInputElement>(null)
  const uploadSequence = useRef(0)
  const activeUpload = useRef<number | null>(null)
  const [file, setFile] = useState<File | null>(null)
  const [dataset, setDataset] = useState<DatasetPreview | null>(() => datasets.find(item => item.preview.dataset_id === initialDatasetId && !item.unavailable)?.preview ?? null)
  const [target, setTarget] = useState('')
  const [task, setTask] = useState<'classification' | 'regression'>('classification')
  const [training, setTraining] = useState<TrainingResult | null>(null)
  const [predictionFile, setPredictionFile] = useState<File | null>(null)
  const [prediction, setPrediction] = useState<PredictionResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')
  const datasetUnavailable = !!dataset && !!datasets.find(item => item.preview.dataset_id === dataset.dataset_id)?.unavailable

  function invalidateTraining() {
    const request = activeTraining.current
    if (request === null) return false
    if (trainingGeneration.current === request) trainingGeneration.current += 1
    activeTraining.current = null
    return true
  }

  useLayoutEffect(() => () => {
    const request = activeTraining.current
    if (request !== null && trainingGeneration.current === request) trainingGeneration.current += 1
    activeTraining.current = null
    activeUpload.current = null
  }, [trainingGeneration])

  function invalidateUpload() {
    if (activeUpload.current === null) return false
    activeUpload.current = null
    return true
  }

  function clearPendingDatasetWork() {
    const training = invalidateTraining()
    const upload = invalidateUpload()
    if (training || upload) setBusy(false)
  }

  function selectDataset(id: string) {
    clearPendingDatasetWork()
    if (fileInput.current) fileInput.current.value = ''
    const selected = datasets.find(item => item.preview.dataset_id === id && !item.unavailable)
    setDataset(selected?.preview ?? null); setFile(null); setTarget(''); setTraining(null)
    setPrediction(null); setPredictionFile(null); setError(''); setMessage('')
  }

  function onFileChange(event: ChangeEvent<HTMLInputElement>) {
    const next = event.target.files?.[0] ?? null
    clearPendingDatasetWork()
    setFile(next); setDataset(null); setTraining(null); setPrediction(null); setPredictionFile(null); setError(''); setMessage('')
    if (next && next.size > MAX_UPLOAD_BYTES) setError('CSV exceeds the 10 MB upload limit.')
    else if (next && !next.name.toLowerCase().endsWith('.csv')) setError('Choose a file with a .csv extension.')
  }

  async function upload(event: FormEvent) {
    event.preventDefault()
    if (!file) return
    const request = ++uploadSequence.current
    activeUpload.current = request
    setBusy(true); setError(''); setMessage('')
    try {
      const result = await previewDataset(file, accessToken)
      if (activeUpload.current !== request) return
      onUploaded(result)
      setDataset(result); setTarget(''); setTraining(null); setPrediction(null)
      setMessage(`Preview ready: ${result.row_count.toLocaleString()} rows and ${result.columns.length} columns.`)
    } catch (cause) {
      if (activeUpload.current === request) setError(cause instanceof Error ? cause.message : 'CSV could not be previewed.')
    } finally {
      if (activeUpload.current === request) { activeUpload.current = null; setBusy(false) }
    }
  }

  async function train(event: FormEvent) {
    event.preventDefault()
    if (!dataset || !target || datasetUnavailable) return
    const request = ++trainingGeneration.current
    activeTraining.current = request
    const isCurrent = () => activeTraining.current === request && trainingGeneration.current === request
    setBusy(true); setError(''); setMessage('')
    try {
      const result = await trainTabularModel(dataset.dataset_id, target, task, accessToken)
      if (!isCurrent()) return
      setTraining(result); onTrainingComplete(result); setPrediction(null)
    } catch (cause) {
      if (isCurrent()) {
        if (isDatasetUnavailable(cause)) onUnavailable(dataset.dataset_id)
        setError(cause instanceof Error ? cause.message : 'Training failed.')
      }
    } finally {
      if (isCurrent()) { activeTraining.current = null; setBusy(false) }
    }
  }

  async function downloadModel() {
    if (!training) return
    setBusy(true); setError('')
    try {
      const blob = await downloadGeneratedModel(training.model_id, accessToken)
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
    try { setPrediction(await predictWithGeneratedModel(training.model_id, predictionFile, accessToken)) }
    catch (cause) { setError(cause instanceof Error ? cause.message : 'Prediction failed.') }
    finally { setBusy(false) }
  }

  async function downloadSample() {
    setBusy(true); setError('')
    try {
      const blob = await downloadSampleCsv(accessToken)
      const objectUrl = URL.createObjectURL(blob)
      const link = document.createElement('a'); link.href = objectUrl; link.download = 'tabular_sample.csv'; link.click()
      URL.revokeObjectURL(objectUrl)
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Sample download failed.') }
    finally { setBusy(false) }
  }

  function reset() {
    clearPendingDatasetWork()
    if (fileInput.current) fileInput.current.value = ''
    setFile(null); setDataset(null); setTarget(''); setTraining(null); setPredictionFile(null); setPrediction(null); setError(''); setMessage('')
  }

  return <>
    <div className="welcome-row"><div><div className="eyebrow">LOCAL TABULAR WORKFLOW</div><h1>AI Model Generator</h1><p>Train and evaluate a small supervised model from your own CSV data.</p></div><button className="secondary-button" onClick={reset}><RotateCcw size={15}/> Start over</button></div>
    <div className="local-model-notice"><BrainCircuit size={18}/><div><strong>Local baseline training</strong><p>Data and generated models stay in backend memory. Up to 2 datasets and 2 models per account are kept, subject to global capacity. Entries expire after one hour of inactivity or on restart. Download a model to keep a copy. This app never loads uploaded model files.</p></div></div>
    {error && <div className="notice error-notice" role="alert"><AlertCircle size={16}/><span>{error}</span></div>}
    {message && <div className="notice model-success" role="status"><CheckCircle2 size={16}/><span>{message}</span></div>}
    {datasets.length > 0 && <section className="panel model-panel">
      <label className="form-field">Session dataset
        <select value={dataset?.dataset_id ?? ''} onChange={event => selectDataset(event.target.value)}>
          <option value="">Choose a session dataset</option>
          {datasets.map(item => <option key={item.preview.dataset_id} value={item.preview.dataset_id} disabled={item.unavailable}>{item.preview.filename}{item.unavailable ? ' (unavailable)' : ''}</option>)}
        </select>
      </label>
    </section>}
    {datasetUnavailable && <p role="alert" className="notice error-notice">This dataset is no longer available. Upload the CSV again or select another dataset.</p>}
    <div className="model-steps">
      <section className="panel model-panel"><div className="model-step-heading"><span className="step-number">1</span><div><h2>Upload a CSV</h2><p>10 MB max · 50,000 rows max · 100 columns max</p></div></div><form onSubmit={upload}><label className="upload-drop"><FileSpreadsheet size={23}/><strong>{file?.name ?? 'Choose a CSV file'}</strong><small>{file ? `${(file.size / 1024).toFixed(1)} KB` : 'CSV encoded as UTF-8'}</small><input ref={fileInput} aria-label="Dataset CSV" type="file" accept=".csv,text/csv" onChange={onFileChange}/></label><div className="model-form-actions"><button className="primary-button" type="submit" disabled={!file || busy || (!!file && (file.size > MAX_UPLOAD_BYTES || !file.name.toLowerCase().endsWith('.csv')))}><Upload size={15}/>{busy && !dataset ? 'Reading CSV…' : 'Upload and preview'}</button><button className="sample-link" type="button" onClick={() => void downloadSample()} disabled={busy}>Download small synthetic sample CSV</button></div></form>{dataset && <DatasetPreviewTable dataset={dataset}/>}</section>
      <section className={`panel model-panel ${!dataset ? 'panel-disabled' : ''}`}><div className="model-step-heading"><span className="step-number">2</span><div><h2>Choose a target and task</h2><p>Preprocessing is fitted on training rows only.</p></div></div><form className="model-setup-form" onSubmit={train}><label>Target column<select value={target} onChange={event => setTarget(event.target.value)} disabled={!dataset || busy}><option value="">Select a target column</option>{dataset?.columns.map(column => <option key={column.name} value={column.name}>{column.name} ({column.dtype}) · {column.missing_values} missing</option>)}</select></label><label>Task type<select value={task} onChange={event => setTask(event.target.value as 'classification' | 'regression')} disabled={!dataset || busy}><option value="classification">Classification</option><option value="regression">Regression</option></select></label><div className="model-help">Missing target values, fewer than 10 rows, a single class, or a class with fewer than 5 examples are rejected with an explanation.</div><button className="primary-button" type="submit" disabled={!dataset || !target || busy || datasetUnavailable}><Play size={15}/>{busy && dataset ? 'Working…' : 'Train and compare baselines'}</button></form></section>
    </div>
    {dataset && !datasetUnavailable && <DatasetIntelligencePanel key={dataset.dataset_id} datasetId={dataset.dataset_id} accessToken={accessToken} onUnavailable={onUnavailable}/>}
    {training && <section className="panel training-result">
      <ModelEvaluationReport training={training} actions={<button className="primary-button" disabled={busy} onClick={() => void downloadModel()}><Download size={15}/> Download best model</button>}/>
      <form className="predict-form" onSubmit={predict}><div><h3>Test predictions on another CSV</h3><p>Use the generated in-memory model and provide all training feature columns.</p></div><label className="prediction-file">{predictionFile?.name ?? 'Choose prediction CSV'}<input aria-label="Prediction CSV" type="file" accept=".csv,text/csv" onChange={event => { setPredictionFile(event.target.files?.[0] ?? null); setPrediction(null); setError('') }}/></label><button className="secondary-button" type="submit" disabled={!predictionFile || busy}>{busy ? 'Predicting…' : 'Run predictions'}</button></form>
      {prediction && <div className="prediction-output" role="status"><strong>{prediction.prediction_count.toLocaleString()} predictions from {prediction.model_name}</strong><p>{prediction.predictions.slice(0, 12).map(value => String(value)).join(' · ')}{prediction.prediction_count > 12 ? ' · …' : ''}</p>{prediction.preview_limited && <small>Only the first 100 predictions are shown.</small>}</div>}
    </section>}
  </>
}
