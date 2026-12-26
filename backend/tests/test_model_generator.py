import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sklearn.model_selection import KFold, cross_validate as sklearn_cross_validate, train_test_split, train_test_split as sklearn_train_test_split
from sklearn.linear_model import Ridge
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline

from app.main import app
from app.api import dependencies
from app.core.config import Settings
from app.models.model_generator import TrainModelResponse
from app.services import tabular_models

USER_A = "11111111-1111-4111-8111-111111111111"
USER_B = "22222222-2222-4222-8222-222222222222"
OWNER_A = USER_A
client = TestClient(app, headers={"Authorization": "Bearer user-a"})
SAMPLE_CSV = Path(__file__).parents[1] / "samples" / "tabular_sample.csv"


@pytest.fixture(autouse=True)
def reset_memory_registries(monkeypatch):
    monkeypatch.setattr(dependencies, "get_settings", lambda: Settings(supabase_url="https://example.supabase.co", supabase_anon_key="anon-test"))
    def make_client(token):
        user_id = USER_A if token == "user-a" else USER_B
        return SimpleNamespace(auth=SimpleNamespace(get_user=lambda _token: SimpleNamespace(user=SimpleNamespace(id=user_id, email=None))))
    monkeypatch.setattr(dependencies, "create_authenticated_client", make_client)
    tabular_models.clear_registries_for_tests()
    yield
    tabular_models.clear_registries_for_tests()


def upload_csv(content: bytes, filename: str = "sample.csv"):
    return client.post("/api/v1/model-generator/datasets/preview", files={"file": (filename, content, "text/csv")})


def test_small_sample_csv_is_available():
    response = client.get("/api/v1/model-generator/sample")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert b"age,monthly_usage,plan,renewed" in response.content


def test_preview_train_compare_download_and_predict():
    preview = upload_csv(SAMPLE_CSV.read_bytes())
    assert preview.status_code == 200
    preview_data = preview.json()
    assert preview_data["row_count"] == 24
    assert [column["name"] for column in preview_data["columns"]][-1] == "renewed"
    assert preview_data["preview_rows"][0]["age"] == 22

    trained = client.post("/api/v1/model-generator/train", json={
        "dataset_id": preview_data["dataset_id"], "target_column": "renewed", "task": "classification",
    })
    assert trained.status_code == 200
    result = trained.json()
    assert result["test_rows"] == 5
    assert result["model_name"] in {"Logistic regression", "Random forest classifier"}
    assert len(result["comparison"]) == 2
    assert result["selection_metric"] == "balanced_accuracy"
    assert result["cross_validation_folds"] >= 2
    assert result["beats_dummy"] is True
    assert result["best_metrics"].keys() == {"accuracy", "balanced_accuracy", "f1_macro"}
    assert result["dummy_metrics"].keys() == {"accuracy", "balanced_accuracy", "f1_macro"}
    assert {"precision", "recall", "f1_score", "confusion_matrix"}.issubset(result["evaluation_metrics"])
    assert all(candidate["metrics"] is not None for candidate in result["comparison"] if candidate["status"] == "success")
    assert all("f1_macro" not in candidate["metrics"] for candidate in result["comparison"] if candidate["status"] == "success")
    TrainModelResponse.model_validate(result)
    assert len(result["test_prediction_preview"]) == result["test_rows"]
    assert "every successfully trained candidate" in result["note"].lower()
    assert "do not change candidate selection" in result["note"]

    model_id = result["model_id"]
    artifact = client.get(f"/api/v1/model-generator/models/{model_id}/download")
    assert artifact.status_code == 200
    assert artifact.headers["content-type"] == "application/octet-stream"
    assert len(artifact.content) > 100

    predictions = client.post(
        f"/api/v1/model-generator/models/{model_id}/predict",
        files={"file": ("new-data.csv", b"age,monthly_usage,plan\n29,35,premium\n50,19,standard\n", "text/csv")},
    )
    assert predictions.status_code == 200
    assert predictions.json()["prediction_count"] == 2
    assert len(predictions.json()["predictions"]) == 2


def test_dataset_and_model_operations_are_scoped_to_authenticated_owner():
    preview = upload_csv(SAMPLE_CSV.read_bytes())
    dataset_id = preview.json()["dataset_id"]
    own_analysis = client.post(f"/api/v1/model-generator/datasets/{dataset_id}/intelligence")
    assert own_analysis.status_code == 200
    own_training = client.post("/api/v1/model-generator/train", json={"dataset_id": dataset_id, "target_column": "renewed", "task": "classification"})
    assert own_training.status_code == 200
    model_id = own_training.json()["model_id"]
    assert client.get(f"/api/v1/model-generator/models/{model_id}/download").status_code == 200

    other_headers = {"Authorization": "Bearer user-b"}
    other_analysis = client.post(f"/api/v1/model-generator/datasets/{dataset_id}/intelligence", headers=other_headers)
    other_training = client.post("/api/v1/model-generator/train", headers=other_headers, json={"dataset_id": dataset_id, "target_column": "renewed", "task": "classification"})
    other_download = client.get(f"/api/v1/model-generator/models/{model_id}/download", headers=other_headers)
    other_prediction = client.post(
        f"/api/v1/model-generator/models/{model_id}/predict", headers=other_headers,
        files={"file": ("new.csv", b"age,monthly_usage,plan\n29,35,premium\n", "text/csv")},
    )
    assert [response.status_code for response in [other_analysis, other_training, other_download, other_prediction]] == [404, 404, 404, 404]
    assert all(response.json()["error"]["code"] == "MODEL_RESOURCE_UNAVAILABLE" for response in [other_analysis, other_training, other_download, other_prediction])
    anonymous = TestClient(app)
    assert anonymous.post(f"/api/v1/model-generator/datasets/{dataset_id}/intelligence").status_code == 401
    assert anonymous.get(f"/api/v1/model-generator/models/{model_id}/download").status_code == 401
    with pytest.raises(tabular_models.ModelInputError):
        tabular_models.get_dataset_snapshot(dataset_id, USER_B)


def test_training_limiter_enforces_global_and_per_user_concurrency(monkeypatch):
    limiter = tabular_models.TrainingLimiter()
    monkeypatch.setattr(tabular_models, "MAX_CONCURRENT_TRAININGS", 1)
    monkeypatch.setattr(tabular_models, "MAX_CONCURRENT_TRAININGS_PER_USER", 1)
    limiter.acquire(OWNER_A)
    with pytest.raises(tabular_models.TrainingLimitError):
        limiter.acquire(OWNER_A)
    with pytest.raises(tabular_models.TrainingLimitError):
        limiter.acquire(USER_B)
    limiter.release(OWNER_A)
    limiter.acquire(USER_B)
    limiter.release(USER_B)


def test_training_limiter_enforces_per_user_and_global_hourly_quotas(monkeypatch):
    limiter = tabular_models.TrainingLimiter()
    monkeypatch.setattr(tabular_models, "MAX_TRAININGS_PER_USER_PER_HOUR", 1)
    monkeypatch.setattr(tabular_models, "MAX_TRAININGS_PER_HOUR", 1)
    limiter.acquire(OWNER_A)
    limiter.release(OWNER_A)
    with pytest.raises(tabular_models.TrainingLimitError, match="rate limit"):
        limiter.acquire(OWNER_A)
    with pytest.raises(tabular_models.TrainingLimitError, match="Global training rate limit"):
        limiter.acquire(USER_B)


def test_training_capacity_returns_structured_429(monkeypatch):
    preview = upload_csv(SAMPLE_CSV.read_bytes())
    monkeypatch.setattr(tabular_models, "MAX_CONCURRENT_TRAININGS", 1)
    tabular_models._training_limiter.acquire(USER_B)
    try:
        response = client.post("/api/v1/model-generator/train", json={"dataset_id": preview.json()["dataset_id"], "target_column": "renewed", "task": "classification"})
        assert response.status_code == 429
        assert response.json()["error"]["code"] == "TRAINING_LIMIT_REACHED"
    finally:
        tabular_models._training_limiter.release(USER_B)


def test_regression_training_reports_rmse_and_r2():
    rows = ["size,rooms,price"] + [f"{size},{size // 20 + 1},{size * 1000}" for size in range(30, 330, 10)]
    preview = upload_csv(("\n".join(rows) + "\n").encode())
    response = client.post("/api/v1/model-generator/train", json={
        "dataset_id": preview.json()["dataset_id"], "target_column": "price", "task": "regression",
    })
    assert response.status_code == 200
    assert response.json()["best_metrics"].keys() == {"rmse", "r2"}
    assert {"mae", "mse", "rmse", "r2"}.issubset(response.json()["evaluation_metrics"])
    assert response.json()["selection_metric"] == "rmse"


def test_response_schema_rejects_task_metric_mismatches_and_contradictory_status():
    preview = upload_csv(SAMPLE_CSV.read_bytes())
    result = client.post("/api/v1/model-generator/train", json={
        "dataset_id": preview.json()["dataset_id"], "target_column": "renewed", "task": "classification",
    }).json()
    TrainModelResponse.model_validate(result)

    wrong_task = dict(result, evaluation_metrics={"mae": 1, "mse": 1, "rmse": 1, "r2": 0})
    with pytest.raises(ValidationError):
        TrainModelResponse.model_validate(wrong_task)

    contradictory = {**result, "comparison": [dict(result["comparison"][0], status="failed"), *result["comparison"][1:]]}
    with pytest.raises(ValidationError):
        TrainModelResponse.model_validate(contradictory)


def test_response_schema_rejects_candidate_task_mismatch():
    preview = upload_csv(SAMPLE_CSV.read_bytes())
    result = client.post("/api/v1/model-generator/train", json={
        "dataset_id": preview.json()["dataset_id"], "target_column": "renewed", "task": "classification",
    }).json()
    candidate_metrics = dict(result["comparison"][0], evaluation_metrics={"mae": 1, "mse": 1, "rmse": 1, "r2": 0})
    with pytest.raises(ValidationError):
        TrainModelResponse.model_validate({**result, "comparison": [candidate_metrics, *result["comparison"][1:]]})


def _valid_classification_response() -> dict:
    preview = upload_csv(SAMPLE_CSV.read_bytes())
    response = client.post("/api/v1/model-generator/train", json={
        "dataset_id": preview.json()["dataset_id"], "target_column": "renewed", "task": "classification",
    })
    assert response.status_code == 200
    return response.json()


def test_response_schema_rejects_selection_metrics_different_from_selected_candidate():
    result = _valid_classification_response()
    selected = next(candidate for candidate in result["comparison"] if candidate["name"] == result["model_name"])
    metric = result["selection_metric"]
    result["selection_metrics"][metric] += 0.01
    assert selected["metrics"][metric] != result["selection_metrics"][metric]
    with pytest.raises(ValidationError):
        TrainModelResponse.model_validate(result)


def test_response_schema_rejects_selected_candidate_evaluation_mismatch():
    result = _valid_classification_response()
    selected = next(candidate for candidate in result["comparison"] if candidate["name"] == result["model_name"])
    selected["evaluation_metrics"]["accuracy"] = 0.01 if result["evaluation_metrics"]["accuracy"] != 0.01 else 0.02
    with pytest.raises(ValidationError):
        TrainModelResponse.model_validate(result)


def test_response_schema_rejects_dummy_legacy_evaluation_mismatch():
    result = _valid_classification_response()
    result["dummy_metrics"]["f1_macro"] = 0.01 if result["dummy_metrics"]["f1_macro"] != 0.01 else 0.02
    with pytest.raises(ValidationError):
        TrainModelResponse.model_validate(result)


def test_classification_metrics_support_binary_and_multiclass_targets():
    binary = tabular_models._metric_report(
        "classification", np.array(["no", "no", "yes", "yes"]), np.array(["no", "yes", "yes", "yes"]), ["no", "yes"],
    )
    assert binary["accuracy"] == pytest.approx(0.75)
    assert binary["confusion_matrix"] == [[1, 1], [0, 2]]
    assert binary["precision"] == pytest.approx((1 + 2 / 3) / 2)
    assert binary["recall"] == pytest.approx(0.75)
    assert binary["f1_score"] == pytest.approx((2 / 3 + 0.8) / 2)

    multiclass = tabular_models._metric_report(
        "classification", np.array(["a", "a", "b", "b", "c", "c"]), np.array(["a", "b", "b", "c", "c", "a"]), ["a", "b", "c"],
    )
    assert multiclass["accuracy"] == pytest.approx(0.5)
    assert multiclass["confusion_matrix"] == [[1, 1, 0], [0, 1, 1], [1, 0, 1]]
    assert multiclass["class_labels"] == ["a", "b", "c"]


def test_multiclass_macro_metrics_and_absent_classes_have_explicit_zero_rows_and_columns():
    metrics = tabular_models._metric_report(
        "classification", np.array(["a", "a", "b", "b"]), np.array(["a", "a", "a", "b"]), ["a", "b", "c"],
    )
    assert metrics["precision"] == pytest.approx((2 / 3 + 1 + 0) / 3)
    assert metrics["recall"] == pytest.approx((1 + 1 / 2 + 0) / 3)
    assert metrics["f1_score"] == pytest.approx((4 / 5 + 2 / 3 + 0) / 3)
    assert metrics["class_labels"] == ["a", "b", "c"]
    assert metrics["confusion_matrix"] == [[2, 0, 0], [1, 1, 0], [0, 0, 0]]
    assert all(sum(row) == 0 for row in [metrics["confusion_matrix"][2]])
    assert all(row[2] == 0 for row in metrics["confusion_matrix"])


def test_regression_metrics_include_mae_mse_rmse_and_r2():
    metrics = tabular_models._metric_report("regression", np.array([1.0, 2.0, 3.0]), np.array([1.0, 4.0, 2.0]))
    assert metrics["mae"] == pytest.approx(1.0)
    assert metrics["mse"] == pytest.approx(5 / 3)
    assert metrics["rmse"] == pytest.approx(np.sqrt(5 / 3))
    assert metrics["r2"] == pytest.approx(-1.5)


def test_constant_target_and_single_row_evaluation_have_finite_r2():
    constant = tabular_models._metric_report("regression", np.array([4.0, 4.0, 4.0]), np.array([3.0, 4.0, 5.0]))
    single = tabular_models._metric_report("regression", np.array([4.0]), np.array([3.0]))
    assert constant["r2"] == 0.0
    assert single["r2"] == 0.0
    assert all(np.isfinite(value) for value in [*constant.values(), *single.values()])


def test_extreme_finite_regression_values_return_sanitized_numerical_error():
    with pytest.raises(tabular_models.ModelInputError, match="non-finite metric"):
        tabular_models._metric_report("regression", np.array([1e308, -1e308]), np.array([-1e308, 1e308]))

    rows = ["feature,target"] + [f"{index},{1e308 if index % 2 else -1e308}" for index in range(30)]
    preview = upload_csv(("\n".join(rows) + "\n").encode())
    response = client.post("/api/v1/model-generator/train", json={
        "dataset_id": preview.json()["dataset_id"], "target_column": "target", "task": "regression",
    })
    assert response.status_code == 422
    assert "too large for safe evaluation" in response.json()["error"]["message"]
    assert "Infinity" not in response.text and "NaN" not in response.text


def test_cv_winner_is_selected_before_all_candidates_share_the_same_holdout(monkeypatch):
    predictions_seen = {}

    class ControlledRegressor(BaseEstimator, RegressorMixin):
        def __init__(self, candidate_name):
            self.candidate_name = candidate_name

        def fit(self, x, y):
            self.fitted_ = True
            return self

        def predict(self, x):
            predictions_seen[self.candidate_name] = tuple(np.asarray(x)[:, 0].tolist())
            if self.candidate_name == "CV winner":
                return np.full(len(x), 10.0)
            return np.asarray(x)[:, 0]

    rows = ["feature,target"] + [f"{index},{index}" for index in range(30)]
    preview = upload_csv(("\n".join(rows) + "\n").encode())
    monkeypatch.setattr(tabular_models, "_candidate_estimators", lambda _: [("CV winner", ControlledRegressor("CV winner")), ("Holdout winner", ControlledRegressor("Holdout winner"))])
    monkeypatch.setattr(tabular_models, "cross_validate", lambda estimator, *args, **kwargs: {"test_score": np.array([-0.1, -0.1]) if estimator.named_steps["model"].candidate_name == "CV winner" else np.array([-1.0, -1.0])})
    monkeypatch.setattr(tabular_models, "_metric_report", lambda task, actual, predicted, labels=None: {"mae": 1.0, "mse": 1.0, "rmse": 1.0, "r2": 0.0})

    result = tabular_models.train_model(preview.json()["dataset_id"], "target", "regression", OWNER_A)
    assert result["model_name"] == "CV winner"
    assert result["selection_metrics"]["rmse"] == pytest.approx(0.1)
    assert result["comparison"][0]["metrics"]["rmse"] < result["comparison"][1]["metrics"]["rmse"]
    assert predictions_seen["CV winner"] == predictions_seen["Holdout winner"]
    assert len(predictions_seen["CV winner"]) == result["test_rows"]


def test_cv_winner_holdout_failure_does_not_replace_it_with_another_candidate(monkeypatch):
    class FailOnHoldoutRegressor(BaseEstimator, RegressorMixin):
        def fit(self, x, y):
            self.fitted_ = True
            return self

        def predict(self, x):
            raise ValueError("private held-out row")

    class WorkingRegressor(BaseEstimator, RegressorMixin):
        def fit(self, x, y):
            self.fitted_ = True
            return self

        def predict(self, x):
            return np.zeros(len(x))

    rows = ["feature,target"] + [f"{index},{index}" for index in range(30)]
    preview = upload_csv(("\n".join(rows) + "\n").encode())
    monkeypatch.setattr(tabular_models, "_candidate_estimators", lambda _: [("CV winner", FailOnHoldoutRegressor()), ("Fallback candidate", WorkingRegressor())])
    monkeypatch.setattr(tabular_models, "cross_validate", lambda estimator, *args, **kwargs: {"test_score": np.array([-0.1, -0.1]) if isinstance(estimator.named_steps["model"], FailOnHoldoutRegressor) else np.array([-100.0, -100.0])})
    monkeypatch.setattr(tabular_models, "_metric_report", lambda task, actual, predicted, labels=None: {"mae": 1.0, "mse": 1.0, "rmse": 1.0, "r2": 0.0})

    response = client.post("/api/v1/model-generator/train", json={
        "dataset_id": preview.json()["dataset_id"], "target_column": "target", "task": "regression",
    })
    assert response.status_code == 422
    body = response.json()["error"]
    assert body["code"] == "SELECTED_CANDIDATE_EVALUATION_FAILED"
    assert body["details"]["selected_model_name"] == "CV winner"
    assert body["details"]["selection_metric"] == "rmse"
    assert "CV winner" in [failure["name"] for failure in body["details"]["candidate_failures"]]
    assert "Fallback candidate" not in [failure["name"] for failure in body["details"]["candidate_failures"]]
    assert "private held-out row" not in str(body)


def test_missing_feature_values_are_imputed_during_evaluation():
    rows = ["number,category,target"]
    rows.extend(f"{'' if index % 7 == 0 else index},{'' if index % 6 == 0 else ('a' if index % 2 else 'b')},{'yes' if index % 2 else 'no'}" for index in range(30))
    preview = upload_csv(("\n".join(rows) + "\n").encode())
    response = client.post("/api/v1/model-generator/train", json={
        "dataset_id": preview.json()["dataset_id"], "target_column": "target", "task": "classification",
    })
    assert response.status_code == 200
    assert response.json()["test_rows"] == 6
    assert all(candidate["metrics"] is not None for candidate in response.json()["comparison"] if candidate["status"] == "success")


def test_test_labels_cannot_affect_model_selection(monkeypatch):
    preview = upload_csv(SAMPLE_CSV.read_bytes())
    dataset_id = preview.json()["dataset_id"]
    original = tabular_models.train_model(dataset_id, "renewed", "classification", OWNER_A)

    def corrupted_test_split(*args, **kwargs):
        x_train, x_test, y_train, y_test = sklearn_train_test_split(*args, **kwargs)
        changed = y_test.map({"yes": "no", "no": "yes"})
        return x_train, x_test, y_train, changed

    monkeypatch.setattr(tabular_models, "train_test_split", corrupted_test_split)
    with_corrupted_test_labels = tabular_models.train_model(dataset_id, "renewed", "classification", OWNER_A)

    assert with_corrupted_test_labels["model_name"] == original["model_name"]
    assert with_corrupted_test_labels["selection_metrics"] == original["selection_metrics"]
    assert with_corrupted_test_labels["best_metrics"] != original["best_metrics"]


def test_reports_warning_when_selected_model_does_not_beat_dummy(monkeypatch):
    preview = upload_csv(SAMPLE_CSV.read_bytes())
    monkeypatch.setattr(tabular_models, "_metric_report", lambda task, actual, predicted, class_labels=None: {"accuracy": 0.5, "balanced_accuracy": 0.4, "precision": 0.4, "recall": 0.4, "f1_score": 0.4, "class_labels": class_labels or [], "confusion_matrix": []})
    result = tabular_models.train_model(preview.json()["dataset_id"], "renewed", "classification", OWNER_A)
    assert result["beats_dummy"] is False
    assert "did not beat the dummy baseline" in result["warning"]


def test_numeric_scaling_is_fitted_inside_training_pipeline(monkeypatch):
    rows = ["feature,target"] + [f"{index * 1000},{index * 3 + 4}" for index in range(20)]
    frame = pd.read_csv(io.StringIO("\n".join(rows)))
    x_train, _, y_train, _ = train_test_split(frame[["feature"]], frame["target"], test_size=0.2, random_state=42)
    preview = upload_csv(("\n".join(rows) + "\n").encode())
    monkeypatch.setattr(tabular_models, "_candidate_estimators", lambda _: [("Ridge regression", Ridge())])
    fold_estimators = []

    def capture_fold_estimators(estimator, features, target, **kwargs):
        result = sklearn_cross_validate(estimator, features, target, return_estimator=True, **kwargs)
        fold_estimators.extend(result.pop("estimator"))
        return result

    monkeypatch.setattr(tabular_models, "cross_validate", capture_fold_estimators)

    response = client.post("/api/v1/model-generator/train", json={
        "dataset_id": preview.json()["dataset_id"], "target_column": "target", "task": "regression",
    })
    assert response.status_code == 200
    pipeline = tabular_models.get_model(response.json()["model_id"], OWNER_A).pipeline
    numeric = pipeline.named_steps["preprocessing"].named_transformers_["numeric"]
    scaler = numeric.named_steps["scaler"]
    assert scaler.mean_[0] == pytest.approx(x_train["feature"].mean())
    assert scaler.mean_[0] != pytest.approx(frame["feature"].mean())

    split_indices = KFold(n_splits=5, shuffle=True, random_state=42).split(x_train, y_train)
    expected_fold_means = [x_train.iloc[fold_train]["feature"].mean() for fold_train, _ in split_indices]
    actual_fold_means = [
        fitted.named_steps["preprocessing"].named_transformers_["numeric"].named_steps["scaler"].mean_[0]
        for fitted in fold_estimators
    ]
    assert len(actual_fold_means) == 5
    assert actual_fold_means == pytest.approx(expected_fold_means)
    assert actual_fold_means[0] != pytest.approx(x_train["feature"].mean())


def test_candidate_failure_is_returned_with_name_and_safe_error(monkeypatch):
    class BrokenRegressor(BaseEstimator, RegressorMixin):
        def fit(self, x, y):
            raise ValueError("sensitive raw row value")

        def predict(self, x):
            raise AssertionError("failed candidate must never be selected")

    rows = ["feature,target"] + [f"{index},{index * 4}" for index in range(20)]
    preview = upload_csv(("\n".join(rows) + "\n").encode())
    monkeypatch.setattr(tabular_models, "_candidate_estimators", lambda _: [("Ridge regression", Ridge()), ("Broken regressor", BrokenRegressor())])

    response = client.post("/api/v1/model-generator/train", json={
        "dataset_id": preview.json()["dataset_id"], "target_column": "target", "task": "regression",
    })
    assert response.status_code == 200
    failure = response.json()["candidate_failures"][0]
    assert failure["name"] == "Broken regressor"
    assert "sensitive raw row value" not in failure["error"]
    assert "Candidate training failed" in failure["error"]


def test_all_candidate_failures_have_structured_safe_details(monkeypatch):
    class BrokenRegressor(BaseEstimator, RegressorMixin):
        def fit(self, x, y):
            raise ValueError("private dataset value")

        def predict(self, x):
            raise AssertionError("failed candidate must not be selected")

    rows = ["feature,target"] + [f"{index},{index * 4}" for index in range(20)]
    preview = upload_csv(("\n".join(rows) + "\n").encode())
    monkeypatch.setattr(tabular_models, "_candidate_estimators", lambda _: [("Broken regressor A", BrokenRegressor()), ("Broken regressor B", BrokenRegressor())])

    response = client.post("/api/v1/model-generator/train", json={
        "dataset_id": preview.json()["dataset_id"], "target_column": "target", "task": "regression",
    })
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "CANDIDATE_TRAINING_FAILED"
    failures = response.json()["error"]["details"]["candidate_failures"]
    assert [failure["name"] for failure in failures] == ["Broken regressor A", "Broken regressor B"]
    assert all("private dataset value" not in failure["error"] for failure in failures)


def test_candidate_programming_defect_is_not_reported_as_user_data_failure(monkeypatch):
    class DefectiveRegressor(BaseEstimator, RegressorMixin):
        def fit(self, x, y):
            raise RuntimeError("implementation defect")

        def predict(self, x):
            raise AssertionError("defective estimator must not be selected")

    rows = ["feature,target"] + [f"{index},{index * 4}" for index in range(20)]
    preview = upload_csv(("\n".join(rows) + "\n").encode())
    monkeypatch.setattr(tabular_models, "_candidate_estimators", lambda _: [("Defective regressor", DefectiveRegressor())])

    with pytest.raises(RuntimeError, match="implementation defect"):
        tabular_models.train_model(preview.json()["dataset_id"], "target", "regression", OWNER_A)


def test_category_preprocessing_is_fitted_on_training_rows_only():
    indices = list(range(20))
    target = ["no" if index % 2 == 0 else "yes" for index in indices]
    train_indices, test_indices = train_test_split(indices, test_size=0.2, random_state=42, stratify=target)
    csv_text = "number,unique_category,target\n" + "\n".join(
        f"{index},category-{index},{target[index]}" for index in indices
    ) + "\n"
    preview = upload_csv(csv_text.encode())
    response = client.post("/api/v1/model-generator/train", json={
        "dataset_id": preview.json()["dataset_id"], "target_column": "target", "task": "classification",
    })
    assert response.status_code == 200
    fitted = tabular_models.get_model(response.json()["model_id"], OWNER_A).pipeline
    preprocessing = fitted.named_steps["preprocessing"]
    categorical_pipeline = preprocessing.named_transformers_["categorical"]
    learned_categories = set(categorical_pipeline.named_steps["one_hot"].categories_[0])
    held_out_categories = {f"category-{index}" for index in test_indices}
    assert held_out_categories.isdisjoint(learned_categories)


@pytest.mark.parametrize(
    ("csv_text", "message"),
    [
        ("feature,target\n1,yes\n2,\n3,no\n4,yes\n5,no\n6,yes\n7,no\n8,yes\n9,no\n10,yes\n", "missing value"),
        ("feature,target\n" + "\n".join(f"{index},only" for index in range(10)) + "\n", "only one class"),
        ("feature,target\n" + "\n".join([*(f"{index},common" for index in range(9)), "9,rare"]) + "\n", "rare class"),
        ("feature,target\n1,a\n2,b\n3,a\n4,b\n5,a\n6,b\n7,a\n8,b\n9,a\n", "at least 10"),
    ],
)
def test_training_rejects_missing_or_unsafe_targets(csv_text: str, message: str):
    preview = upload_csv(csv_text.encode())
    assert preview.status_code == 200
    response = client.post("/api/v1/model-generator/train", json={
        "dataset_id": preview.json()["dataset_id"], "target_column": "target", "task": "classification",
    })
    assert response.status_code == 422
    assert message in response.json()["error"]["message"].lower()


def test_regression_rejects_non_numeric_target():
    preview = upload_csv(("feature,target\n" + "\n".join(f"{index},word{index}" for index in range(10)) + "\n").encode())
    response = client.post("/api/v1/model-generator/train", json={
        "dataset_id": preview.json()["dataset_id"], "target_column": "target", "task": "regression",
    })
    assert response.status_code == 422
    assert "finite numeric" in response.json()["error"]["message"]


def test_csv_validation_and_upload_limits():
    assert upload_csv(b"", "empty.csv").status_code == 422
    assert upload_csv(b"feature,target\n1,a\n", "bad.txt").status_code == 422
    assert upload_csv(b"a,a\n1,2\n").status_code == 422
    assert upload_csv(b"feature,target\n\xff,yes\n").status_code == 422
    assert upload_csv(b"feature,target\n" + b"1,yes\n" * 50_001).status_code == 413
    many_columns = (",".join(f"c{index}" for index in range(101)) + "\n" + ",".join("1" for _ in range(101)) + "\n").encode()
    assert upload_csv(many_columns).status_code == 413
    assert upload_csv(b"a,b\n" + b"x" * (tabular_models.MAX_FILE_BYTES + 1)).status_code == 413


def test_dataset_and_model_caches_are_bounded():
    content = b"feature,target\n1,no\n2,yes\n3,no\n4,yes\n5,no\n6,yes\n7,no\n8,yes\n9,no\n10,yes\n"
    dataset_ids = [upload_csv(content).json()["dataset_id"] for _ in range(tabular_models.MAX_DATASETS_PER_USER + 1)]
    assert len(tabular_models._datasets) == tabular_models.MAX_DATASETS_PER_USER
    evicted = client.post("/api/v1/model-generator/train", json={
        "dataset_id": dataset_ids[0], "target_column": "target", "task": "classification",
    })
    assert evicted.status_code == 404

    model_ids = [str(index) for index in range(tabular_models.MAX_MODELS_PER_USER + 1)]
    for model_id in model_ids:
        tabular_models._store_model(model_id, tabular_models.ModelEntry(Pipeline(steps=[]), ["feature"], "target", "classification", "test", OWNER_A))
    assert len(tabular_models._models) == tabular_models.MAX_MODELS_PER_USER
    assert client.get(f"/api/v1/model-generator/models/{model_ids[0]}/download").status_code == 404


def test_prediction_requires_features_and_does_not_accept_model_uploads():
    preview = upload_csv(SAMPLE_CSV.read_bytes())
    trained = client.post("/api/v1/model-generator/train", json={
        "dataset_id": preview.json()["dataset_id"], "target_column": "renewed", "task": "classification",
    }).json()
    model_id = trained["model_id"]
    missing = client.post(f"/api/v1/model-generator/models/{model_id}/predict", files={"file": ("missing.csv", b"age\n30\n", "text/csv")})
    assert missing.status_code == 422
    assert "missing required feature" in missing.json()["error"]["message"].lower()
    assert client.post("/api/v1/model-generator/models/upload", files={"file": ("model.joblib", b"not a model", "application/octet-stream")}).status_code == 404
