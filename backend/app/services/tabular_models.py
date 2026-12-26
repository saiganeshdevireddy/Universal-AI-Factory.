from __future__ import annotations

import csv
import io
import math
import threading
import time
from collections import OrderedDict, Counter, deque
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, precision_score, recall_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from app.core.config import get_settings

Task = Literal["classification", "regression"]
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_ROWS = 50_000
MAX_COLUMNS = 100
MAX_CSV_LINE_CHARS = 256 * 1024
MIN_TRAIN_ROWS = 10
MIN_CLASS_ROWS = 5
MAX_DATASETS_IN_MEMORY = 12
MAX_MODELS_IN_MEMORY = 12
MAX_DATASETS_PER_USER = 2
MAX_MODELS_PER_USER = 2
MAX_DATASET_BYTES_PER_USER = 32 * 1024 * 1024
MAX_DATASET_BYTES_TOTAL = 128 * 1024 * 1024
CACHE_IDLE_TTL_SECONDS = 60 * 60
MAX_PREDICTION_PREVIEW = 100
MAX_CONCURRENT_TRAININGS = 2
MAX_CONCURRENT_TRAININGS_PER_USER = 1
MAX_TRAININGS_PER_USER_PER_HOUR = 5
MAX_TRAININGS_PER_HOUR = 60
TRAINING_QUOTA_WINDOW_SECONDS = 60 * 60
MAX_TRACKED_TRAINING_USERS = 2048


class ModelInputError(ValueError):
    """A user-correctable CSV or training configuration issue."""


class TrainingLimitError(ModelInputError):
    """Raised when a per-user or global training limit has been reached."""


class CacheCapacityError(ModelInputError):
    """The process-local cache cannot accept this resource."""


class CandidateTrainingError(ModelInputError):
    """Raised when every candidate fails for an expected data/configuration reason."""

    def __init__(self, failures: list[dict[str, str]]):
        self.candidate_failures = failures
        super().__init__("No candidate model could train. Review the candidate failure details.")


class CandidateEvaluationError(ModelInputError):
    """The CV-selected model could not produce a safe held-out evaluation report."""

    def __init__(self, selected_model_name: str, selection_metric: str, selection_value: float, failures: list[dict[str, str]]):
        self.selected_model_name = selected_model_name
        self.selection_metric = selection_metric
        self.selection_value = selection_value
        self.candidate_failures = failures
        super().__init__("The cross-validation-selected model could not be evaluated on the held-out split.")


@dataclass
class DatasetEntry:
    frame: pd.DataFrame
    filename: str
    owner_id: str
    memory_bytes: int = 0
    last_access: float = field(default_factory=time.monotonic)


@dataclass
class ModelEntry:
    pipeline: Pipeline
    feature_columns: list[str]
    target_column: str
    task: Task
    model_name: str
    owner_id: str
    last_access: float = field(default_factory=time.monotonic)


_datasets: OrderedDict[str, DatasetEntry] = OrderedDict()
_models: OrderedDict[str, ModelEntry] = OrderedDict()
_registry_lock = threading.RLock()


def _prune_expired(cache):
    cutoff = time.monotonic() - CACHE_IDLE_TTL_SECONDS
    for key in [key for key, entry in cache.items() if entry.last_access <= cutoff]:
        del cache[key]


def _store_owned(cache, key, entry, *, total_limit, user_limit, byte_limit=None, total_bytes=None):
    """Evict only this owner's oldest entries. Reject global overflow atomically."""
    with _registry_lock:
        _prune_expired(cache)
        own = [k for k, v in cache.items() if v.owner_id == entry.owner_id]
        victims = []
        remaining = list(own)
        size = getattr(entry, "memory_bytes", 0)
        if byte_limit is not None and size > byte_limit:
            raise CacheCapacityError("Dataset exceeds the per-account memory limit.")
        while remaining and (len(remaining) >= user_limit or (byte_limit is not None and sum(cache[k].memory_bytes for k in remaining) + size > byte_limit)):
            victims.append(remaining.pop(0))
        if len(cache) - len(victims) >= total_limit:
            raise CacheCapacityError("Model service cache is full. Try again later.")
        if total_bytes is not None and sum(v.memory_bytes for k, v in cache.items() if k not in victims) + size > total_bytes:
            raise CacheCapacityError("Dataset memory capacity is currently full. Try again later.")
        for victim in victims:
            del cache[victim]
        cache[key] = entry
        cache.move_to_end(key)


class TrainingLimiter:
    """Process-local quotas and concurrency bounds for CPU-intensive training."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_total = 0
        self._active_by_user: dict[str, int] = {}
        self._starts_by_user: OrderedDict[str, deque[float]] = OrderedDict()
        self._global_starts: deque[float] = deque()

    def acquire(self, owner_id: str) -> None:
        now = time.monotonic()
        cutoff = now - TRAINING_QUOTA_WINDOW_SECONDS
        with self._lock:
            while self._global_starts and self._global_starts[0] <= cutoff:
                self._global_starts.popleft()
            for user, starts in list(self._starts_by_user.items()):
                while starts and starts[0] <= cutoff:
                    starts.popleft()
                if not starts and self._active_by_user.get(user, 0) == 0:
                    del self._starts_by_user[user]
            if self._active_by_user.get(owner_id, 0) >= MAX_CONCURRENT_TRAININGS_PER_USER:
                raise TrainingLimitError("A training run is already active for this account. Try again when it finishes.")
            if self._active_total >= MAX_CONCURRENT_TRAININGS:
                raise TrainingLimitError("Training capacity is currently full. Try again shortly.")
            starts = self._starts_by_user.get(owner_id)
            if starts is None:
                if len(self._starts_by_user) >= MAX_TRACKED_TRAINING_USERS:
                    raise TrainingLimitError("Training capacity is currently full. Try again shortly.")
                starts = deque()
                self._starts_by_user[owner_id] = starts
            if len(starts) >= MAX_TRAININGS_PER_USER_PER_HOUR:
                raise TrainingLimitError("Training rate limit reached for this account. Try again later.")
            if len(self._global_starts) >= MAX_TRAININGS_PER_HOUR:
                raise TrainingLimitError("Global training rate limit reached. Try again later.")
            starts.append(now)
            self._starts_by_user.move_to_end(owner_id)
            self._global_starts.append(now)
            self._active_by_user[owner_id] = self._active_by_user.get(owner_id, 0) + 1
            self._active_total += 1

    def release(self, owner_id: str) -> None:
        with self._lock:
            active = self._active_by_user.get(owner_id, 0)
            if active <= 1:
                self._active_by_user.pop(owner_id, None)
            else:
                self._active_by_user[owner_id] = active - 1
            if self._active_total:
                self._active_total -= 1

    def clear(self) -> None:
        with self._lock:
            self._active_total = 0
            self._active_by_user.clear()
            self._starts_by_user.clear()
            self._global_starts.clear()


_training_limiter = TrainingLimiter()


def _decode_and_validate_csv(content: bytes, filename: str) -> pd.DataFrame:
    if len(content) > MAX_FILE_BYTES:
        raise ModelInputError("CSV exceeds the 10 MB upload limit.")
    if not content:
        raise ModelInputError("The uploaded CSV is empty.")
    if not filename.lower().endswith(".csv"):
        raise ModelInputError("Upload a file with a .csv extension.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ModelInputError("CSV must be encoded as UTF-8.") from exc
    if any(len(line) > MAX_CSV_LINE_CHARS for line in io.StringIO(text)):
        raise ModelInputError("A CSV line exceeds the 256 KiB character limit. Split or shorten the input fields.")
    try:
        reader = csv.reader(io.StringIO(text))
        header = next(reader)
    except (csv.Error, StopIteration) as exc:
        raise ModelInputError("CSV must include a header row and data.") from exc
    if not header or all(not column.strip() for column in header):
        raise ModelInputError("CSV must include at least one named column.")
    if any(not column.strip() for column in header):
        raise ModelInputError("Every CSV column must have a name.")
    if len(header) > MAX_COLUMNS:
        raise ModelInputError("CSV exceeds the 100-column limit.")
    if len(set(header)) != len(header):
        raise ModelInputError("CSV column names must be unique.")
    try:
        rows = 0
        for row in reader:
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            rows += 1
            if rows > MAX_ROWS:
                raise ModelInputError("CSV exceeds the 50,000-row limit.")
            if len(row) > len(header):
                raise ModelInputError("CSV rows cannot contain more fields than the header.")
    except csv.Error as exc:
        raise ModelInputError("CSV could not be parsed. Check the row format and field sizes.") from exc
    try:
        frame = pd.read_csv(io.StringIO(text), low_memory=False)
    except (pd.errors.ParserError, UnicodeError, ValueError) as exc:
        raise ModelInputError("CSV could not be parsed. Check that each row has the same number of fields.") from exc
    if frame.empty:
        raise ModelInputError("CSV has a header but no data rows.")
    if len(frame) > MAX_ROWS:
        raise ModelInputError("CSV exceeds the 50,000-row limit.")
    return frame


def preview_dataset(content: bytes, filename: str, owner_id: str) -> dict[str, Any]:
    frame = _decode_and_validate_csv(content, filename)
    if len(frame.columns) < 2:
        raise ModelInputError("A model dataset needs at least one feature column and one target column.")
    dataset_id = str(uuid4())
    entry = DatasetEntry(frame=frame, filename=filename, owner_id=owner_id, memory_bytes=int(frame.memory_usage(index=True, deep=True).sum()))
    _store_owned(_datasets, dataset_id, entry, total_limit=MAX_DATASETS_IN_MEMORY, user_limit=MAX_DATASETS_PER_USER,
                 byte_limit=MAX_DATASET_BYTES_PER_USER, total_bytes=MAX_DATASET_BYTES_TOTAL)
    columns = []
    for name in frame.columns:
        series = frame[name]
        columns.append({
            "name": str(name),
            "dtype": str(series.dtype),
            "missing_values": int(series.isna().sum()),
            "distinct_values": int(series.nunique(dropna=True)),
        })
    sample = frame.head(8).astype(object).where(pd.notna(frame.head(8)), None).to_dict(orient="records")
    return {"dataset_id": dataset_id, "filename": filename, "row_count": int(len(frame)), "columns": columns, "preview_rows": _json_safe(sample)}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    if pd.isna(value):
        return None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _make_preprocessor(features: pd.DataFrame, *, scale_numeric: bool = False) -> ColumnTransformer:
    numeric_columns = [name for name in features.columns if pd.api.types.is_numeric_dtype(features[name])]
    categorical_columns = [name for name in features.columns if name not in numeric_columns]
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler(with_mean=False)))
    numeric = Pipeline(numeric_steps)
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
    ])
    transformers = []
    if numeric_columns:
        transformers.append(("numeric", numeric, numeric_columns))
    if categorical_columns:
        transformers.append(("categorical", categorical, categorical_columns))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _candidate_estimators(task: Task) -> list[tuple[str, Any]]:
    if task == "classification":
        return [
            ("Logistic regression", LogisticRegression(max_iter=800, random_state=42)),
            ("Random forest classifier", RandomForestClassifier(n_estimators=40, max_depth=8, max_leaf_nodes=64, min_samples_leaf=2, random_state=42, n_jobs=1)),
        ]
    return [
        ("Ridge regression", Ridge()),
        ("Random forest regressor", RandomForestRegressor(n_estimators=40, max_depth=8, max_leaf_nodes=64, min_samples_leaf=2, random_state=42, n_jobs=1)),
    ]


def _metric_report(task: Task, actual: np.ndarray, predicted: np.ndarray, class_labels: list[Any] | None = None) -> dict[str, Any]:
    if task == "classification":
        labels = class_labels or list(pd.unique(np.concatenate((actual, predicted))))
        metrics = {
            "accuracy": float(accuracy_score(actual, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
            "precision": float(precision_score(actual, predicted, labels=labels, average="macro", zero_division=0)),
            "recall": float(recall_score(actual, predicted, labels=labels, average="macro", zero_division=0)),
            "f1_score": float(f1_score(actual, predicted, labels=labels, average="macro", zero_division=0)),
            "class_labels": [_json_safe(label) for label in labels],
            "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).astype(int).tolist(),
        }
    else:
        actual_values = np.asarray(actual, dtype=float)
        predicted_values = np.asarray(predicted, dtype=float)
        with np.errstate(over="ignore", invalid="ignore"):
            residuals = actual_values - predicted_values
            absolute_error_sum = np.sum(np.abs(residuals))
            squared_error_sum = np.sum(np.square(residuals))
            centered_actual = actual_values - np.mean(actual_values)
            total_sum_of_squares = np.sum(np.square(centered_actual))
        if not np.isfinite(actual_values).all() or not np.isfinite(predicted_values).all() or not np.isfinite(residuals).all() or not np.isfinite([absolute_error_sum, squared_error_sum, total_sum_of_squares]).all():
            raise ModelInputError("Evaluation produced a non-finite metric. Check for extreme numeric values and rescale the target data.")
        with np.errstate(over="ignore", invalid="ignore"):
            mae = float(mean_absolute_error(actual, predicted))
            mse = float(mean_squared_error(actual, predicted))
            r2 = float(r2_score(actual, predicted)) if len(actual) > 1 else 0.0
        metrics = {"mae": mae, "mse": mse, "rmse": float(math.sqrt(mse)), "r2": r2}
    if any(isinstance(value, (float, np.floating)) and not math.isfinite(float(value)) for value in metrics.values()):
        raise ModelInputError("Evaluation produced a non-finite metric. Check for extreme numeric values and rescale the target data.")
    return metrics


def _lookup_dataset(dataset_id: str, owner_id: str) -> DatasetEntry:
    with _registry_lock:
        _prune_expired(_datasets)
        entry = _datasets.get(dataset_id)
        if entry is None or entry.owner_id != owner_id:
            raise ModelInputError("Dataset was not found. Upload it again; in-memory datasets expire when the backend restarts or the cache is full.")
        _datasets.move_to_end(dataset_id)
        entry.last_access = time.monotonic()
        return entry


def get_dataset_snapshot(dataset_id: str, owner_id: str) -> tuple[pd.DataFrame, str]:
    """Return an isolated copy of a cached dataset and its filename."""
    with _registry_lock:
        _prune_expired(_datasets)
        entry = _datasets.get(dataset_id)
        if entry is None or entry.owner_id != owner_id:
            raise ModelInputError("Dataset was not found. Upload it again; in-memory datasets expire when the backend restarts or the cache is full.")
        _datasets.move_to_end(dataset_id)
        entry.last_access = time.monotonic()
        return entry.frame.copy(deep=True), entry.filename


def _store_model(model_id: str, entry: ModelEntry) -> None:
    _store_owned(_models, model_id, entry, total_limit=MAX_MODELS_IN_MEMORY, user_limit=MAX_MODELS_PER_USER)


def get_model(model_id: str, owner_id: str) -> ModelEntry:
    with _registry_lock:
        _prune_expired(_models)
        entry = _models.get(model_id)
        if entry is None or entry.owner_id != owner_id:
            raise ModelInputError("Generated model was not found. Train it again; in-memory models expire when the backend restarts or the cache is full.")
        _models.move_to_end(model_id)
        entry.last_access = time.monotonic()
        return entry


def train_model(dataset_id: str, target_column: str, task: Task, owner_id: str) -> dict[str, Any]:
    # Reject inaccessible IDs before consuming an account's training quota.
    _lookup_dataset(dataset_id, owner_id)
    _training_limiter.acquire(owner_id)
    try:
        return _train_model(dataset_id, target_column, task, owner_id)
    finally:
        _training_limiter.release(owner_id)


def _train_model(dataset_id: str, target_column: str, task: Task, owner_id: str) -> dict[str, Any]:
    entry = _lookup_dataset(dataset_id, owner_id)
    frame = entry.frame.copy()
    if target_column not in frame.columns:
        raise ModelInputError("Choose a target column from the uploaded dataset.")
    missing_targets = int(frame[target_column].isna().sum())
    if missing_targets:
        raise ModelInputError(f"Target column has {missing_targets} missing value(s). Remove or fill them before training.")
    if len(frame) < MIN_TRAIN_ROWS:
        raise ModelInputError(f"Too few rows to train. Provide at least {MIN_TRAIN_ROWS} complete rows.")
    features = frame.drop(columns=[target_column]).replace([np.inf, -np.inf], np.nan)
    limits = get_settings()
    if len(frame) > limits.max_training_rows or frame.size > limits.max_training_cells:
        raise ModelInputError(f"Training exceeds the limit of {limits.max_training_rows} rows or {limits.max_training_cells} cells. Use a smaller dataset.")
    encoded_features = 0
    for column in features.columns:
        if pd.api.types.is_numeric_dtype(features[column]):
            encoded_features += 1
        else:
            cardinality = int(features[column].nunique(dropna=True))
            if cardinality > limits.max_category_values:
                raise ModelInputError(f"A categorical feature exceeds the {limits.max_category_values} distinct-value limit. Remove or recode high-cardinality features.")
            encoded_features += max(1, cardinality)
    if encoded_features > limits.max_encoded_features:
        raise ModelInputError(f"Encoded features exceed the limit of {limits.max_encoded_features}. Reduce feature cardinality or column count.")
    all_empty = [str(column) for column in features.columns if features[column].isna().all()]
    if all_empty:
        raise ModelInputError("Feature columns contain no usable values: " + ", ".join(all_empty[:5]))
    if task == "regression":
        target = pd.to_numeric(frame[target_column], errors="coerce")
        if target.isna().any() or not np.isfinite(target.to_numpy(dtype=float)).all():
            raise ModelInputError("Regression target must contain only finite numeric values and no missing values.")
        safe_target_magnitude = math.sqrt(np.finfo(np.float64).max / (4 * len(target)))
        if float(np.max(np.abs(target.to_numpy(dtype=float)))) > safe_target_magnitude:
            raise ModelInputError("Regression target magnitude is too large for safe evaluation. Rescale target values and try again.")
    else:
        target = frame[target_column]
        class_counts = Counter(target.tolist())
        if len(class_counts) > limits.max_classification_classes:
            raise ModelInputError(f"Classification exceeds the limit of {limits.max_classification_classes} classes. Combine classes before training.")
        if len(class_counts) < 2:
            raise ModelInputError("Classification target has only one class. Provide at least two target classes.")
        rare = [label for label, count in class_counts.items() if count < MIN_CLASS_ROWS]
        if rare:
            raise ModelInputError(f"Classification target has {len(rare)} rare class(es) with fewer than {MIN_CLASS_ROWS} rows. Add more examples or combine rare classes.")
    try:
        stratify = target if task == "classification" else None
        x_train, x_test, y_train, y_test = train_test_split(
            features, target, test_size=0.2, random_state=42, stratify=stratify,
        )
    except ValueError as exc:
        raise ModelInputError(f"Dataset is too small for the selected {task} train/test split. Add more examples per class or increase the dataset size.") from exc

    if task == "classification":
        dummy = DummyClassifier(strategy="most_frequent")
    else:
        dummy = DummyRegressor(strategy="mean")
    try:
        dummy.fit(x_train, y_train)
    except (ValueError, TypeError) as exc:
        raise ModelInputError("Could not fit the dummy baseline. Check the target values and data types.") from exc

    comparison: list[dict[str, Any]] = []
    fitted: dict[str, Pipeline] = {}
    test_predictions: dict[str, np.ndarray] = {}
    failures = []
    if task == "classification":
        fold_count = min(5, min(Counter(y_train.tolist()).values()))
        if fold_count < 2:
            raise ModelInputError("Cross-validation needs at least 2 training examples in every class. Add more rows for the rarest class.")
        splitter = StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=42)
        scoring = "balanced_accuracy"
        primary_metric = "balanced_accuracy"
    else:
        fold_count = min(5, len(y_train))
        if fold_count < 2:
            raise ModelInputError("Cross-validation needs at least 2 training rows. Add more rows to this dataset.")
        splitter = KFold(n_splits=fold_count, shuffle=True, random_state=42)
        scoring = "neg_root_mean_squared_error"
        primary_metric = "rmse"
    for name, estimator in _candidate_estimators(task):
        scale_numeric = isinstance(estimator, (LogisticRegression, Ridge))
        pipeline = Pipeline([("preprocessing", _make_preprocessor(x_train, scale_numeric=scale_numeric)), ("model", estimator)])
        try:
            cv_result = cross_validate(
                pipeline, x_train, y_train, cv=splitter, scoring=scoring,
                error_score="raise", return_train_score=False,
            )
            values = np.asarray(cv_result["test_score"], dtype=float)
            if not np.isfinite(values).all():
                raise ValueError("Cross-validation produced non-finite scores.")
            if task == "classification":
                selection_metrics = {"balanced_accuracy": float(np.mean(values)), "balanced_accuracy_std": float(np.std(values))}
            else:
                rmse_values = -values
                selection_metrics = {"rmse": float(np.mean(rmse_values)), "rmse_std": float(np.std(rmse_values))}
            comparison.append({"name": name, "status": "success", "metrics": selection_metrics, "error": None, "evaluation_metrics": None, "evaluation_error": None})
            fitted[name] = pipeline
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            safe_error = "Candidate training failed; check feature values and preprocessing compatibility."
            failures.append(f"{name}: {safe_error}")
            comparison.append({"name": name, "status": "failed", "metrics": {}, "error": safe_error, "evaluation_metrics": None, "evaluation_error": None})
    if not comparison:
        raise ModelInputError("No baseline model could train on these columns. Check for unsupported or unusable values. " + " ".join(failures))

    # Refit eligible pipelines using only the training partition before choosing a winner.
    # No holdout prediction or evaluation result participates in this eligibility decision.
    for candidate in comparison:
        if candidate["status"] != "success":
            continue
        try:
            fitted[candidate["name"]].fit(x_train, y_train)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            candidate["status"] = "failed"
            candidate["metrics"] = {}
            candidate["error"] = "Candidate training failed; check feature values and preprocessing compatibility."

    class_labels = list(pd.unique(y_train)) if task == "classification" else None
    successful = [item for item in comparison if item["status"] == "success"]
    if not successful:
        raise CandidateTrainingError([
            {"name": item["name"], "error": item["error"]}
            for item in comparison if item["status"] == "failed"
        ])
    best = max(successful, key=lambda item: item["metrics"][primary_metric]) if task == "classification" else min(successful, key=lambda item: item["metrics"][primary_metric])
    chosen_pipeline = fitted[best["name"]]

    # The winner is fixed from training-only CV before the holdout is touched.
    evaluation_failures = []
    for candidate in successful:
        try:
            predictions = fitted[candidate["name"]].predict(x_test)
            candidate["evaluation_metrics"] = _metric_report(task, y_test.to_numpy(), predictions, class_labels)
            test_predictions[candidate["name"]] = predictions
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            safe_error = "Candidate held-out evaluation failed; the candidate was not ranked using test results."
            candidate["evaluation_error"] = safe_error
            evaluation_failures.append({"name": candidate["name"], "error": safe_error})

    if best["evaluation_metrics"] is None:
        raise CandidateEvaluationError(
            selected_model_name=best["name"],
            selection_metric=primary_metric,
            selection_value=best["metrics"][primary_metric],
            failures=evaluation_failures,
        )
    chosen_test_predictions = test_predictions[best["name"]]
    try:
        dummy_test_predictions = dummy.predict(x_test)
        dummy_test_metrics = _metric_report(task, y_test.to_numpy(), dummy_test_predictions, class_labels)
    except (ValueError, TypeError, ArithmeticError) as exc:
        raise ModelInputError("Could not evaluate the dummy baseline on the held-out test set. Check the target values and data types.") from exc
    best_evaluation_metrics = best["evaluation_metrics"]
    best_test_metrics = (
        {"accuracy": best_evaluation_metrics["accuracy"], "balanced_accuracy": best_evaluation_metrics["balanced_accuracy"], "f1_macro": best_evaluation_metrics["f1_score"]}
        if task == "classification"
        else {"rmse": best_evaluation_metrics["rmse"], "r2": best_evaluation_metrics["r2"]}
    )
    legacy_dummy_metrics = (
        {"accuracy": dummy_test_metrics["accuracy"], "balanced_accuracy": dummy_test_metrics["balanced_accuracy"], "f1_macro": dummy_test_metrics["f1_score"]}
        if task == "classification"
        else {"rmse": dummy_test_metrics["rmse"], "r2": dummy_test_metrics["r2"]}
    )
    model_id = str(uuid4())
    model_entry = ModelEntry(
        pipeline=chosen_pipeline,
        feature_columns=[str(column) for column in features.columns],
        target_column=target_column,
        task=task,
        model_name=best["name"],
        owner_id=owner_id,
    )
    _store_model(model_id, model_entry)
    beat_dummy = best_test_metrics[primary_metric] > dummy_test_metrics[primary_metric] if task == "classification" else best_test_metrics[primary_metric] < dummy_test_metrics[primary_metric]
    samples = [
        {"actual": _json_safe(actual), "predicted": _json_safe(predicted)}
        for actual, predicted in zip(y_test.to_numpy()[:MAX_PREDICTION_PREVIEW], chosen_test_predictions[:MAX_PREDICTION_PREVIEW])
    ]
    return {
        "model_id": model_id,
        "model_name": best["name"],
        "task": task,
        "target_column": target_column,
        "dataset_rows": int(len(frame)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "missing_target_rows": missing_targets,
        "primary_metric": primary_metric,
        "best_metrics": best_test_metrics,
        "dummy_metrics": legacy_dummy_metrics,
        "evaluation_metrics": best_evaluation_metrics,
        "dummy_evaluation_metrics": dummy_test_metrics,
        "selection_metrics": best["metrics"],
        "selection_metric": primary_metric,
        "cross_validation_folds": fold_count,
        "beats_dummy": beat_dummy,
        "warning": None if beat_dummy else "The selected model did not beat the dummy baseline on the held-out test set. Treat it as a baseline, not a useful predictive model.",
        "comparison": comparison,
        "candidate_failures": [
            *[{"name": item["name"], "error": item["error"]} for item in comparison if item["status"] == "failed"],
            *evaluation_failures,
        ],
        "test_prediction_preview": samples,
        "prediction_preview_count": len(samples),
        "note": "Candidates are selected using cross-validation on training data only. Every successfully trained candidate and the dummy baseline are reported on the same held-out evaluation split; those results do not change candidate selection. Generated models are kept in memory and can expire after inactivity, be evicted by newer models for your account, or disappear on restart. Downloads use pickle-based joblib; only load model files you trust. This app never loads uploaded model files.",
    }


def download_model_bytes(model_id: str, owner_id: str) -> bytes:
    entry = get_model(model_id, owner_id)
    output = io.BytesIO()
    joblib.dump({
        "pipeline": entry.pipeline,
        "feature_columns": entry.feature_columns,
        "target_column": entry.target_column,
        "task": entry.task,
        "model_name": entry.model_name,
    }, output, compress=3)
    return output.getvalue()


def predict_csv(model_id: str, content: bytes, filename: str, owner_id: str) -> dict[str, Any]:
    model = get_model(model_id, owner_id)
    frame = _decode_and_validate_csv(content, filename)
    missing_columns = [column for column in model.feature_columns if column not in frame.columns]
    if missing_columns:
        raise ModelInputError("Prediction CSV is missing required feature column(s): " + ", ".join(missing_columns[:8]))
    features = frame[model.feature_columns].replace([np.inf, -np.inf], np.nan)
    try:
        predictions = model.pipeline.predict(features)
    except (ValueError, TypeError) as exc:
        raise ModelInputError("Could not predict from this CSV. Check the feature values and column types.") from exc
    return {
        "model_id": model_id,
        "model_name": model.model_name,
        "task": model.task,
        "prediction_count": len(predictions),
        "predictions": [_json_safe(prediction) for prediction in predictions[:MAX_PREDICTION_PREVIEW]],
        "preview_limited": len(predictions) > MAX_PREDICTION_PREVIEW,
    }


def clear_registries_for_tests() -> None:
    with _registry_lock:
        _datasets.clear()
        _models.clear()
    _training_limiter.clear()
