from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TrainModelRequest(BaseModel):
    dataset_id: str = Field(min_length=1, max_length=64)
    target_column: str = Field(min_length=1, max_length=256)
    task: Literal["classification", "regression"]


class FiniteResponseModel(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)


class ClassificationMetrics(FiniteResponseModel):
    accuracy: float = Field(ge=0, le=1)
    balanced_accuracy: float = Field(ge=0, le=1)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1_score: float = Field(ge=0, le=1)
    class_labels: list[Any]
    confusion_matrix: list[list[int]]

    @model_validator(mode="after")
    def validate_matrix_shape(self):
        size = len(self.class_labels)
        typed_labels = {(type(label).__name__, repr(label)) for label in self.class_labels}
        if size < 2 or len(typed_labels) != size:
            raise ValueError("Classification metrics need at least two unique class labels.")
        if len(self.confusion_matrix) != size or any(len(row) != size for row in self.confusion_matrix):
            raise ValueError("Confusion matrix dimensions must match the class labels.")
        if any(value < 0 for row in self.confusion_matrix for value in row):
            raise ValueError("Confusion matrix counts cannot be negative.")
        return self


class RegressionMetrics(FiniteResponseModel):
    mae: float = Field(ge=0)
    mse: float = Field(ge=0)
    rmse: float = Field(ge=0)
    r2: float


class LegacyClassificationMetrics(FiniteResponseModel):
    accuracy: float = Field(ge=0, le=1)
    balanced_accuracy: float = Field(ge=0, le=1)
    f1_macro: float = Field(ge=0, le=1)


class LegacyRegressionMetrics(FiniteResponseModel):
    rmse: float = Field(ge=0)
    r2: float


class CandidateEvaluation(FiniteResponseModel):
    name: str
    status: Literal["success", "failed"]
    metrics: dict[str, float]
    error: str | None = None
    evaluation_metrics: ClassificationMetrics | RegressionMetrics | None = None
    evaluation_error: str | None = None

    @model_validator(mode="after")
    def validate_candidate_state(self):
        if self.status == "failed":
            if not self.error or self.metrics or self.evaluation_metrics is not None or self.evaluation_error is not None:
                raise ValueError("Failed candidates must have an error and no successful metrics.")
        else:
            if self.error or not self.metrics:
                raise ValueError("Successful candidates must include selection metrics and no training error.")
            if any(not key or not isinstance(value, (int, float)) for key, value in self.metrics.items()):
                raise ValueError("Candidate selection metrics must contain numeric values.")
            if self.evaluation_metrics is None and not self.evaluation_error:
                raise ValueError("Successful candidates need evaluation metrics or a sanitized evaluation error.")
            if self.evaluation_metrics is not None and self.evaluation_error is not None:
                raise ValueError("A candidate cannot have both evaluation metrics and an evaluation error.")
        return self


class CandidateFailure(FiniteResponseModel):
    name: str
    error: str


class TestPrediction(FiniteResponseModel):
    actual: Any
    predicted: Any


class TrainModelResponse(FiniteResponseModel):
    model_id: str
    model_name: str
    task: Literal["classification", "regression"]
    target_column: str
    dataset_rows: int
    train_rows: int
    test_rows: int
    missing_target_rows: int
    primary_metric: str
    best_metrics: LegacyClassificationMetrics | LegacyRegressionMetrics
    dummy_metrics: LegacyClassificationMetrics | LegacyRegressionMetrics
    evaluation_metrics: ClassificationMetrics | RegressionMetrics
    dummy_evaluation_metrics: ClassificationMetrics | RegressionMetrics
    selection_metrics: dict[str, float]
    selection_metric: str
    cross_validation_folds: int
    beats_dummy: bool
    warning: str | None
    comparison: list[CandidateEvaluation]
    candidate_failures: list[CandidateFailure]
    test_prediction_preview: list[TestPrediction]
    prediction_preview_count: int
    note: str

    @model_validator(mode="after")
    def validate_task_metrics(self):
        is_classification = self.task == "classification"
        expected_legacy = LegacyClassificationMetrics if is_classification else LegacyRegressionMetrics
        expected_evaluation = ClassificationMetrics if is_classification else RegressionMetrics
        if not isinstance(self.best_metrics, expected_legacy) or not isinstance(self.dummy_metrics, expected_legacy):
            raise ValueError("Best and dummy metrics must match the requested task.")
        if not isinstance(self.evaluation_metrics, expected_evaluation) or not isinstance(self.dummy_evaluation_metrics, expected_evaluation):
            raise ValueError("Evaluation metrics must match the requested task.")
        expected_selection = "balanced_accuracy" if is_classification else "rmse"
        if self.primary_metric != expected_selection or self.selection_metric != expected_selection:
            raise ValueError("Selection metrics must match the requested task.")
        expected_std = f"{expected_selection}_std"
        if set(self.selection_metrics) != {expected_selection, expected_std}:
            raise ValueError("The selected model must include its cross-validation selection score.")
        for candidate in self.comparison:
            if candidate.status == "success" and self.selection_metric not in candidate.metrics:
                raise ValueError("Successful candidates must include the configured selection metric.")
            if candidate.status == "success":
                if set(candidate.metrics) != {expected_selection, expected_std}:
                    raise ValueError("Successful candidates must contain only the expected cross-validation score and spread.")
            if candidate.status == "failed" and (candidate.evaluation_metrics is not None or candidate.evaluation_error is not None):
                raise ValueError("Failed candidates cannot contain evaluation results.")
            if candidate.evaluation_metrics is not None and not isinstance(candidate.evaluation_metrics, expected_evaluation):
                raise ValueError("Candidate evaluation metrics must match the requested task.")
            if candidate.status == "success" and candidate.evaluation_metrics is None and not candidate.evaluation_error:
                raise ValueError("Successful candidates need evaluation metrics or an evaluation error.")
            if candidate.evaluation_metrics is not None and candidate.evaluation_error is not None:
                raise ValueError("Candidates cannot contain both evaluation metrics and an evaluation error.")
        selected_candidate = next((
            candidate for candidate in self.comparison
            if candidate.name == self.model_name and candidate.status == "success" and candidate.evaluation_metrics is not None
        ), None)
        if selected_candidate is None:
            raise ValueError("The selected model must have successful held-out evaluation metrics.")
        if self.model_name not in {candidate.name for candidate in self.comparison if candidate.status == "success"}:
            raise ValueError("The selected model must be a successful candidate.")
        if any(selected_candidate.metrics[key] != self.selection_metrics[key] for key in self.selection_metrics.keys() & selected_candidate.metrics.keys()):
            raise ValueError("Top-level selection metrics must match the selected candidate's cross-validation metrics.")
        selected_evaluation = selected_candidate.evaluation_metrics.model_dump()
        top_level_evaluation = self.evaluation_metrics.model_dump()
        shared_evaluation_keys = selected_evaluation.keys() & top_level_evaluation.keys()
        if any(selected_evaluation[key] != top_level_evaluation[key] for key in shared_evaluation_keys):
            raise ValueError("Top-level evaluation metrics must match the selected candidate's evaluation metrics.")
        if is_classification:
            best = self.best_metrics
            evaluation = self.evaluation_metrics
            if best.f1_macro != evaluation.f1_score or best.accuracy != evaluation.accuracy or best.balanced_accuracy != evaluation.balanced_accuracy:
                raise ValueError("Legacy best metrics must match the selected model evaluation metrics.")
            dummy_legacy = self.dummy_metrics.model_dump()
            dummy_full = self.dummy_evaluation_metrics.model_dump()
            dummy_key_map = {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy", "f1_macro": "f1_score"}
        else:
            if self.best_metrics.rmse != self.evaluation_metrics.rmse or self.best_metrics.r2 != self.evaluation_metrics.r2:
                raise ValueError("Legacy best metrics must match the selected model evaluation metrics.")
            dummy_legacy = self.dummy_metrics.model_dump()
            dummy_full = self.dummy_evaluation_metrics.model_dump()
            dummy_key_map = {"rmse": "rmse", "r2": "r2"}
        if any(dummy_legacy[legacy_key] != dummy_full[full_key] for legacy_key, full_key in dummy_key_map.items()):
            raise ValueError("Legacy dummy metrics must match the dummy evaluation metrics.")
        return self
