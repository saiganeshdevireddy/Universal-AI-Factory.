import { useLayoutEffect, useRef, useState, type ChangeEvent, type FormEvent } from 'react'
import { AlertCircle, Database, Upload } from 'lucide-react'
import { DatasetIntelligencePanel } from './DatasetIntelligencePanel'
import { DatasetPreviewTable } from './DatasetPreviewTable'
import { previewDataset, type DatasetPreview } from './lib/api'
import { validateCsv, type SessionDataset } from './lib/datasetCatalog'

type Props = {
  accessToken: string
  datasets: SessionDataset[]
  onUploaded: (preview: DatasetPreview) => void
  onUnavailable: (id: string) => void
  onUse: (id: string) => void
  onRemove: (id: string) => void
}

export function DatasetManagerPage({ accessToken, datasets, onUploaded, onUnavailable, onUse, onRemove }: Props) {
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [file, setFile] = useState<File | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')
  const generation = useRef(0)
  const selectionVersion = useRef(0)
  useLayoutEffect(() => () => { generation.current += 1 }, [])
  const selected = datasets.find(item => item.preview.dataset_id === selectedId) ?? datasets[0]
  const fileError = file ? validateCsv(file) : null

  function changeFile(event: ChangeEvent<HTMLInputElement>) {
    generation.current += 1
    setBusy(false); setFile(event.target.files?.[0] ?? null); setError(''); setMessage('')
  }

  async function upload(event: FormEvent) {
    event.preventDefault()
    if (!file || validateCsv(file)) return
    const request = ++generation.current
    const selection = selectionVersion.current
    setBusy(true); setError(''); setMessage('')
    try {
      const preview = await previewDataset(file, accessToken)
      if (request !== generation.current) return
      onUploaded(preview)
      if (selection === selectionVersion.current) setSelectedId(preview.dataset_id)
      setMessage('Dataset added to this session.')
    } catch (cause) {
      if (request === generation.current) setError(cause instanceof Error ? cause.message : 'CSV upload failed.')
    } finally {
      if (request === generation.current) setBusy(false)
    }
  }

  return <>
    <div className="welcome-row"><div><div className="eyebrow">WORKSPACE</div><h1>Dataset Manager</h1><p>Browse and inspect CSV datasets uploaded during this session.</p></div></div>
    <p className="local-model-notice">This catalog is held in this dashboard session. Backend datasets can expire, be evicted, or disappear when the server restarts.</p>
    <section className="panel model-panel">
      <h2>Upload a CSV</h2><p>UTF-8 CSV · up to 10 MB</p>
      <form onSubmit={upload} className="model-setup-form">
        <label>Dataset CSV<input type="file" accept=".csv,text/csv" onChange={changeFile}/></label>
        {fileError && <p role="alert">{fileError}</p>}
        {error && <div className="notice error-notice" role="alert"><AlertCircle size={16}/> {error}</div>}
        {message && <p role="status">{message}</p>}
        <button className="primary-button" disabled={!file || !!fileError || busy} type="submit"><Upload size={15}/> {busy ? 'Uploading…' : error ? 'Retry upload' : 'Upload and preview'}</button>
      </form>
    </section>
    <div className="dataset-workspace">
      <section className="panel dataset-catalog"><div className="panel-heading"><div><h2>Session datasets</h2><p>{datasets.length} in this session</p></div><Database size={18}/></div>
        {datasets.length === 0 ? <p className="empty-state">No datasets yet. Upload a CSV to get started.</p> :
          <ul className="dataset-catalog-list">{datasets.map(item => <li key={item.preview.dataset_id}>
            <button className="secondary-button" aria-pressed={selected?.preview.dataset_id === item.preview.dataset_id} onClick={() => { selectionVersion.current += 1; setSelectedId(item.preview.dataset_id) }}>
              {item.preview.filename} · {item.preview.row_count.toLocaleString()} rows · {item.preview.columns.length} columns{item.unavailable ? ' · Unavailable' : ''}
            </button>
          </li>)}</ul>}
      </section>
      {selected && <section className="panel dataset-detail">
        <h2>{selected.preview.filename}</h2>
        {selected.unavailable ? <p role="status">This dataset is no longer available on the backend. Upload the CSV again to use it.</p> :
          <><DatasetPreviewTable dataset={selected.preview}/>
            <h3>Column information</h3>
            <div className="table-scroll"><table><thead><tr><th scope="col">Column</th><th scope="col">Type</th><th scope="col">Missing</th><th scope="col">Distinct</th></tr></thead>
              <tbody>{selected.preview.columns.map(column => <tr key={column.name}><th scope="row">{column.name}</th><td>{column.dtype}</td><td>{column.missing_values}</td><td>{column.distinct_values}</td></tr>)}</tbody>
            </table></div>
            <button className="primary-button" onClick={() => onUse(selected.preview.dataset_id)}>Use in Model Generator</button>
            <DatasetIntelligencePanel key={selected.preview.dataset_id} datasetId={selected.preview.dataset_id} accessToken={accessToken} onUnavailable={onUnavailable}/>
          </>}
        <button className="secondary-button" onClick={() => onRemove(selected.preview.dataset_id)}>Remove from session</button>
      </section>}
    </div>
  </>
}
