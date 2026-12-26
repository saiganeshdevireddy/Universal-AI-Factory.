import pandas as pd
import pytest
from types import SimpleNamespace
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import app
from app.api import dependencies
from app.core.config import Settings
from app.models.dataset_intelligence import DatasetIntelligenceResponse
from app.services import dataset_intelligence, tabular_models

USER_A = "11111111-1111-4111-8111-111111111111"
USER_B = "22222222-2222-4222-8222-222222222222"
client = TestClient(app, headers={"Authorization": "Bearer user-a"})


@pytest.fixture(autouse=True)
def clear_datasets(monkeypatch):
    monkeypatch.setattr(dependencies, "get_settings", lambda: Settings(supabase_url="https://example.supabase.co", supabase_anon_key="anon-test"))
    def make_client(token):
        user_id = USER_A if token == "user-a" else USER_B
        return SimpleNamespace(auth=SimpleNamespace(get_user=lambda _token: SimpleNamespace(user=SimpleNamespace(id=user_id, email=None))))
    monkeypatch.setattr(dependencies, "create_authenticated_client", make_client)
    tabular_models.clear_registries_for_tests()
    yield
    tabular_models.clear_registries_for_tests()


def upload_csv(content: bytes, filename: str = "profile.csv") -> dict:
    response = client.post("/api/v1/model-generator/datasets/preview", files={"file": (filename, content, "text/csv")})
    assert response.status_code == 200
    return response.json()


def analyze(dataset_id: str):
    return client.post(f"/api/v1/model-generator/datasets/{dataset_id}/intelligence")


def test_numeric_and_categorical_summaries_are_deterministic_and_capped():
    rows = ["amount,segment,target", "1,red,no", "2,blue,yes", "3,red,no", "100,green,yes", "4,blue,no", "5,red,yes", "6,blue,no"]
    preview = upload_csv(("\n".join(rows) + "\n").encode())
    response = analyze(preview["dataset_id"])
    assert response.status_code == 200
    result = response.json()
    DatasetIntelligenceResponse.model_validate(result)

    amount = next(column for column in result["columns"] if column["name"] == "amount")
    assert amount["inferred_type"] == "numeric"
    assert amount["numeric_summary"]["min"] == 1
    assert amount["numeric_summary"]["max"] == 100
    assert amount["numeric_summary"]["median"] == pytest.approx(4)
    assert amount["numeric_summary"]["outlier_count"] == 1
    segment = next(column for column in result["columns"] if column["name"] == "segment")
    assert segment["inferred_type"] == "categorical"
    top_value = segment["categorical_summary"]["top_values"][0]
    assert top_value["value"] == "red"
    assert top_value["count"] == 3
    assert top_value["percent"] == pytest.approx(3 / 7 * 100)
    assert top_value["value_truncated"] is False
    assert isinstance(top_value["category_id"], int)
    assert len(segment["categorical_summary"]["top_values"]) <= 5


def test_boolean_datetime_and_text_columns_are_detected_without_returning_text_values():
    rows = [
        "flag,created,description,target",
        "yes,2024-01-01,This is a rather lengthy text field that exceeds the defined text detection threshold for profiling.,a",
        "no,2024-02-01,Another rather lengthy text field that exceeds the defined text detection threshold for profiling.,b",
        "yes,2024-03-01,A third lengthy text value that exceeds the defined text detection threshold for profiling.,a",
        "no,2024-04-01,A fourth lengthy text value that exceeds the defined text detection threshold for profiling.,b",
    ]
    preview = upload_csv(("\n".join(rows) + "\n").encode())
    result = analyze(preview["dataset_id"]).json()
    by_name = {column["name"]: column for column in result["columns"]}
    assert by_name["flag"]["inferred_type"] == "boolean"
    assert by_name["created"]["inferred_type"] == "datetime"
    assert by_name["created"]["datetime_summary"]["earliest"].startswith("2024-01-01")
    assert by_name["description"]["inferred_type"] == "text"
    assert by_name["description"]["text_summary"]["median_length"] >= 80
    assert "This is a rather lengthy" not in str(by_name["description"])


def test_missing_duplicates_constant_and_all_missing_columns_are_reported():
    rows = ["number,mostly_empty,constant,target", "1,,same,no", "2,,same,yes", "2,,same,yes", "4,,same,no"]
    preview = upload_csv(("\n".join(rows) + "\n").encode())
    result = analyze(preview["dataset_id"]).json()
    assert result["quality"] == {
        "duplicate_rows": 1,
        "missing_cells": 4,
        "total_cells": 16,
        "complete_rows": 0,
        "missing_percent": pytest.approx(25),
    }
    columns = {column["name"]: column for column in result["columns"]}
    assert columns["mostly_empty"]["missing_count"] == 4
    assert columns["mostly_empty"]["inferred_type"] == "numeric"
    assert columns["mostly_empty"]["numeric_summary"] is None
    assert columns["constant"]["is_constant"] is True
    codes = {warning["code"] for warning in result["warnings"]}
    assert {"DUPLICATE_ROWS", "ALL_MISSING", "CONSTANT_COLUMN", "HIGH_MISSINGNESS"}.issubset(codes)


def test_minimal_and_empty_dataframes_are_profiled_without_division_errors():
    minimal = dataset_intelligence.profile_dataframe("one-row", "tiny.csv", pd.DataFrame({"x": [1], "label": ["only"]}))
    assert minimal["row_count"] == 1
    assert minimal["quality"]["missing_percent"] == 0
    assert next(column for column in minimal["columns"] if column["name"] == "x")["is_constant"] is True

    empty_frame = pd.DataFrame({"numeric": pd.Series(dtype="float64"), "text": pd.Series(dtype="object")})
    empty = dataset_intelligence.profile_dataframe("empty", "empty.csv", empty_frame)
    DatasetIntelligenceResponse.model_validate(empty)
    assert empty["row_count"] == 0
    assert empty["quality"]["total_cells"] == 0
    assert empty["quality"]["missing_percent"] == 0


def test_iqr_outlier_count_uses_the_standard_one_point_five_iqr_fence():
    summary, non_finite = dataset_intelligence._numeric_summary(pd.Series([1, 2, 3, 4, 100], dtype=float))
    assert summary is not None
    assert summary["outlier_count"] == 1
    assert non_finite == 0


def test_numeric_summary_uses_population_standard_deviation_and_expected_quartiles():
    summary, non_finite = dataset_intelligence._numeric_summary(pd.Series([1, 2, 3, 4], dtype=float))
    assert summary == pytest.approx({
        "min": 1, "max": 4, "mean": 2.5, "median": 2.5,
        "std": 1.11803398875, "q1": 1.75, "q3": 3.25, "outlier_count": 0,
    })
    assert non_finite == 0


def test_extreme_finite_numeric_values_remain_finite_and_non_finite_values_warn():
    import numpy as np

    extreme, non_finite = dataset_intelligence._numeric_summary(pd.Series([np.finfo(float).max / 4, np.finfo(float).max / 2, np.finfo(float).max * 0.75]))
    assert extreme is not None
    assert all(pd.notna(value) and abs(value) != float("inf") for value in extreme.values() if isinstance(value, float))
    assert non_finite == 0

    result = dataset_intelligence.profile_dataframe("non-finite", "non-finite.csv", pd.DataFrame({"number": [1.0, float("inf"), 3.0]}))
    column = result["columns"][0]
    assert column["non_finite_count"] == 1
    assert column["numeric_summary"]["mean"] == 2
    assert any(warning["code"] == "NON_FINITE_NUMERIC" for warning in result["warnings"])


def test_unknown_and_high_cardinality_columns_are_identified():
    frame = pd.DataFrame({"unknown": [None] * 25, "identifier": [f"item-{index}" for index in range(25)]})
    result = dataset_intelligence.profile_dataframe("types", "types.csv", frame)
    columns = {column["name"]: column for column in result["columns"]}
    assert columns["unknown"]["inferred_type"] == "unknown"
    assert columns["identifier"]["inferred_type"] == "categorical"
    assert any(warning["code"] == "HIGH_CARDINALITY" for warning in result["warnings"])


def test_categorical_summary_caps_count_and_label_size():
    frame = pd.DataFrame({"category": ["x" * 200, "x" * 200, "short", "short", "short", "other"]})
    result = dataset_intelligence.profile_dataframe("bounded", "bounded.csv", frame)
    values = result["columns"][0]["categorical_summary"]["top_values"]
    assert len(values) <= dataset_intelligence.CATEGORICAL_FREQUENCY_LIMIT
    assert all(len(value["value"]) <= dataset_intelligence.CATEGORICAL_VALUE_LENGTH_LIMIT for value in values)


def test_truncated_category_values_keep_distinct_non_raw_identities():
    prefix = "sensitive-" + ("x" * 120)
    frame = pd.DataFrame({"category": [prefix + "alpha", prefix + "beta", "short", "short", "short"]})
    values = dataset_intelligence.profile_dataframe("labels", "labels.csv", frame)["columns"][0]["categorical_summary"]["top_values"]
    long_values = [item for item in values if item["value_truncated"]]
    assert len(long_values) == 2
    assert long_values[0]["value"] == long_values[1]["value"]
    assert long_values[0]["category_id"] != long_values[1]["category_id"]
    assert all(item["value"] not in {prefix + "alpha", prefix + "beta"} for item in long_values)


def test_snapshot_is_deep_copied_and_does_not_mutate_cached_dataset():
    preview = upload_csv(b"feature,target\n1,a\n2,b\n")
    snapshot, filename = tabular_models.get_dataset_snapshot(preview["dataset_id"], USER_A)
    snapshot.loc[0, "feature"] = 999
    snapshot.loc[1, "target"] = "changed"

    current, current_filename = tabular_models.get_dataset_snapshot(preview["dataset_id"], USER_A)
    assert filename == current_filename == "profile.csv"
    assert current["feature"].tolist() == [1, 2]
    assert current["target"].tolist() == ["a", "b"]


def test_expired_dataset_id_returns_structured_not_found_error():
    response = analyze("expired-id")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "MODEL_RESOURCE_UNAVAILABLE"


def test_dataset_owner_cannot_be_changed_by_reusing_an_id():
    preview = upload_csv(b"feature,target\n1,a\n2,b\n3,a\n4,b\n")
    headers = {"Authorization": "Bearer user-b"}
    response = client.post(f"/api/v1/model-generator/datasets/{preview['dataset_id']}/intelligence", headers=headers)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "MODEL_RESOURCE_UNAVAILABLE"


def test_response_schema_rejects_bad_dimensions_non_finite_stats_and_wrong_summary_type():
    preview = upload_csv(b"value,target\n1,a\n2,b\n3,a\n4,b\n")
    result = analyze(preview["dataset_id"]).json()

    bad_dimensions = {**result, "column_count": result["column_count"] + 1}
    with pytest.raises(ValidationError):
        DatasetIntelligenceResponse.model_validate(bad_dimensions)

    bad_finite_value = {**result, "columns": [dict(result["columns"][0], numeric_summary={**result["columns"][0]["numeric_summary"], "mean": float("inf")}), *result["columns"][1:]]}
    with pytest.raises(ValidationError):
        DatasetIntelligenceResponse.model_validate(bad_finite_value)

    bad_summary_type = {**result, "columns": [dict(result["columns"][0], categorical_summary={"top_values": []}), *result["columns"][1:]]}
    with pytest.raises(ValidationError):
        DatasetIntelligenceResponse.model_validate(bad_summary_type)


def test_response_schema_rejects_constant_and_duplicate_count_contradictions():
    preview = upload_csv(b"value,target\n1,a\n2,b\n3,a\n4,b\n")
    result = analyze(preview["dataset_id"]).json()

    bad_constant = {**result, "columns": [dict(result["columns"][0], is_constant=True), *result["columns"][1:]]}
    with pytest.raises(ValidationError):
        DatasetIntelligenceResponse.model_validate(bad_constant)

    bad_duplicate_count = {**result, "quality": {**result["quality"], "duplicate_rows": result["row_count"]}}
    with pytest.raises(ValidationError):
        DatasetIntelligenceResponse.model_validate(bad_duplicate_count)
