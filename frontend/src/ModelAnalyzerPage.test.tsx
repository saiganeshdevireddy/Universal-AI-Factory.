import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { ModelAnalyzerPage } from './ModelAnalyzerPage'
import type { TrainingResult } from './lib/api'

afterEach(cleanup)

const classification: TrainingResult = {
  model_id: 'm1', model_name: 'Classifier', task: 'classification', target_column: 'label',
  dataset_rows: 20, train_rows: 16, test_rows: 4, missing_target_rows: 0,
  primary_metric: 'balanced_accuracy', selection_metric: 'balanced_accuracy',
  selection_metrics: { balanced_accuracy: 0.8 }, cross_validation_folds: 3, beats_dummy: true, warning: null,
  best_metrics: { accuracy: 0.75, balanced_accuracy: 0.75, f1_macro: 0.75 },
  dummy_metrics: { accuracy: 0.5, balanced_accuracy: 0.5, f1_macro: 0.33 },
  evaluation_metrics: { accuracy: 0.75, balanced_accuracy: 0.75, precision: 0.8, recall: 0.75, f1_score: 0.73, class_labels: ['no', 'yes'], confusion_matrix: [[2, 0], [1, 1]] },
  dummy_evaluation_metrics: { accuracy: 0.5, balanced_accuracy: 0.5, precision: 0.25, recall: 0.5, f1_score: 0.33, class_labels: ['no', 'yes'], confusion_matrix: [[2, 0], [2, 0]] },
  comparison: [
    { name: 'Classifier', status: 'success', metrics: { balanced_accuracy: 0.8 }, error: null, evaluation_metrics: { accuracy: 0.75, balanced_accuracy: 0.75, precision: 0.8, recall: 0.75, f1_score: 0.73, class_labels: ['no', 'yes'], confusion_matrix: [[2, 0], [1, 1]] }, evaluation_error: null },
    { name: 'Other', status: 'failed', metrics: {}, error: 'Training failed', evaluation_metrics: null, evaluation_error: null },
  ],
  candidate_failures: [{ name: 'Other', error: 'Training failed' }],
  test_prediction_preview: [{ actual: 'yes', predicted: 'no' }], prediction_preview_count: 1, note: 'Held-out evaluation.',
}

const regression: TrainingResult = {
  ...classification, model_id: 'm2', model_name: 'Ridge', task: 'regression', target_column: 'price',
  primary_metric: 'rmse', selection_metric: 'rmse', selection_metrics: { rmse: 2 },
  best_metrics: { rmse: 2, r2: 0.8 }, dummy_metrics: { rmse: 4, r2: 0.1 },
  evaluation_metrics: { mae: 1, mse: 4, rmse: 2, r2: 0.8 },
  dummy_evaluation_metrics: { mae: 3, mse: 16, rmse: 4, r2: 0.1 },
  comparison: [{ name: 'Ridge', status: 'success', metrics: { rmse: 2 }, error: null, evaluation_metrics: { mae: 1, mse: 4, rmse: 2, r2: 0.8 }, evaluation_error: null }],
  candidate_failures: [],
}

describe('Model Analyzer', () => {
  it('offers navigation when no run is available', () => {
    const navigate = vi.fn()
    render(<ModelAnalyzerPage training={null} onGenerate={navigate}/>)
    expect(screen.getByText('No evaluation yet')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /open model generator/i }))
    expect(navigate).toHaveBeenCalledOnce()
  })

  it('shows classification candidates, baseline, failures and confusion matrix', () => {
    render(<ModelAnalyzerPage training={classification} onGenerate={vi.fn()}/>)
    expect(screen.getByRole('heading', { name: /classifier/i })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: /confusion matrix/i })).toBeInTheDocument()
    for (const label of ['Macro Precision', 'Macro Recall', 'Macro F1']) {
      expect(screen.getByRole('columnheader', { name: label })).toBeInTheDocument()
    }
    const baseline = screen.getByRole('row', { name: /dummy baseline/i })
    expect(within(baseline).getAllByText('0.5000')).toHaveLength(3)
    expect(screen.getByText('Selected').closest('tr')).toHaveClass('best-row')
    expect(screen.getByRole('row', { name: /other.*training failed/i })).toBeInTheDocument()
  })

  it('shows regression metrics without a confusion matrix', () => {
    render(<ModelAnalyzerPage training={regression} onGenerate={vi.fn()}/>)
    expect(screen.getByRole('columnheader', { name: 'rmse' })).toBeInTheDocument()
    expect(screen.getByRole('columnheader', { name: 'r2' })).toBeInTheDocument()
    expect(screen.getByRole('row', { name: /ridge/i })).toHaveTextContent('2.0000')
    expect(screen.queryByRole('heading', { name: /confusion matrix/i })).not.toBeInTheDocument()
  })
})
