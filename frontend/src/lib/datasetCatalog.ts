import type { DatasetPreview } from './api'

export type SessionDataset = { preview: DatasetPreview; unavailable: boolean }

export function validateCsv(file: File): string | null {
  if (file.size > 10 * 1024 * 1024) return 'CSV exceeds the 10 MB upload limit.'
  if (!file.name.toLowerCase().endsWith('.csv')) return 'Choose a file with a .csv extension.'
  return null
}
