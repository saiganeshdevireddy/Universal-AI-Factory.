from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split, train_test_split as sklearn_train_test_split
from sklearn.pipeline import Pipeline

from app.main import app
from app.services import tabular_models

client = TestClient(app)
SAMPLE_CSV = Path(__file__).parents[1] / "samples" / "tabular_sample.csv"


@pytest.fixture(autouse=True)
def reset_memory_registries():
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
    assert "accuracy" in result["best_metrics"]
    assert "accuracy" in result["dummy_metrics"]
    assert len(result["test_prediction_preview"]) == result["test_rows"]
    assert "held-out test set was used once" in result["note"]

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


def test_regression_training_reports_rmse_and_r2():
    rows = ["size,rooms,price"] + [f"{size},{size // 20 + 1},{size * 1000}" for size in range(30, 330, 10)]
    preview = upload_csv(("\n".join(rows) + "\n").encode())
    response = client.post("/api/v1/model-generator/train", json={
        "dataset_id": preview.json()["dataset_id"], "target_column": "price", "task": "regression",
    })
    assert response.status_code == 200
    assert "rmse" in response.json()["best_metrics"]
    assert "r2" in response.json()["best_metrics"]
    assert response.json()["selection_metric"] == "rmse"


def test_test_labels_cannot_affect_model_selection(monkeypatch):
    preview = upload_csv(SAMPLE_CSV.read_bytes())
    dataset_id = preview.json()["dataset_id"]
    original = tabular_models.train_model(dataset_id, "renewed", "classification")

    def corrupted_test_split(*args, **kwargs):
        x_train, x_test, y_train, y_test = sklearn_train_test_split(*args, **kwargs)
        changed = y_test.map({"yes": "no", "no": "yes"})
        return x_train, x_test, y_train, changed

    monkeypatch.setattr(tabular_models, "train_test_split", corrupted_test_split)
    with_corrupted_test_labels = tabular_models.train_model(dataset_id, "renewed", "classification")

    assert with_corrupted_test_labels["model_name"] == original["model_name"]
    assert with_corrupted_test_labels["selection_metrics"] == original["selection_metrics"]
    assert with_corrupted_test_labels["best_metrics"] != original["best_metrics"]


def test_reports_warning_when_selected_model_does_not_beat_dummy(monkeypatch):
    preview = upload_csv(SAMPLE_CSV.read_bytes())

    def uninformative_test_split(*args, **kwargs):
        x_train, x_test, y_train, y_test = sklearn_train_test_split(*args, **kwargs)
        return x_train, x_test, y_train, y_test.map(lambda _: "unseen-test-label")

    monkeypatch.setattr(tabular_models, "train_test_split", uninformative_test_split)
    result = tabular_models.train_model(preview.json()["dataset_id"], "renewed", "classification")
    assert result["beats_dummy"] is False
    assert "did not beat the dummy baseline" in result["warning"]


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
    fitted = tabular_models.get_model(response.json()["model_id"]).pipeline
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
    dataset_ids = [upload_csv(content).json()["dataset_id"] for _ in range(tabular_models.MAX_DATASETS_IN_MEMORY + 1)]
    assert len(tabular_models._datasets) == tabular_models.MAX_DATASETS_IN_MEMORY
    evicted = client.post("/api/v1/model-generator/train", json={
        "dataset_id": dataset_ids[0], "target_column": "target", "task": "classification",
    })
    assert evicted.status_code == 404

    model_ids = [str(index) for index in range(tabular_models.MAX_MODELS_IN_MEMORY + 1)]
    for model_id in model_ids:
        tabular_models._store_model(model_id, tabular_models.ModelEntry(Pipeline(steps=[]), ["feature"], "target", "classification", "test"))
    assert len(tabular_models._models) == tabular_models.MAX_MODELS_IN_MEMORY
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
