import type { DatasetPreview } from './lib/api'

export function DatasetPreviewTable({ dataset }: { dataset: DatasetPreview }) {
  return <div className="dataset-preview">
    <div className="preview-heading"><div><h3>Dataset preview</h3><p>{dataset.row_count.toLocaleString()} rows · {dataset.columns.length} columns · {dataset.filename}</p></div><span className="preview-badge">In memory</span></div>
    <div className="table-scroll"><table><thead><tr>{dataset.columns.map(column => <th scope="col" key={column.name}>{column.name}<small>{column.dtype}</small></th>)}</tr></thead>
      <tbody>{dataset.preview_rows.map((row, index) => <tr key={index}>{dataset.columns.map(column => <td key={column.name}>{String(row[column.name] ?? '—')}</td>)}</tr>)}</tbody>
    </table></div>
  </div>
}
