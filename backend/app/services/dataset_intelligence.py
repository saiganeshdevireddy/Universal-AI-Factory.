from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from app.models.dataset_intelligence import DatasetIntelligenceResponse
from app.services import tabular_models

HIGH_MISSINGNESS_THRESHOLD = 0.50
HIGH_CARDINALITY_THRESHOLD = 0.90
HIGH_CARDINALITY_MIN_DISTINCT = 20
TEXT_MEDIAN_LENGTH_THRESHOLD = 80
CATEGORICAL_FREQUENCY_LIMIT = 5
CATEGORICAL_VALUE_LENGTH_LIMIT = 120
IQR_FENCE_MULTIPLIER = 1.5
DATETIME_PARSE_THRESHOLD = 0.90


def _percent(numerator: int, denominator: int) -> float:
    return float(numerator * 100 / denominator) if denominator else 0.0


def _datetime_values(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=True, format="mixed")


def _infer_type(series: pd.Series) -> tuple[str, pd.Series | None]:
    if pd.api.types.is_bool_dtype(series.dtype):
        return "boolean", None
    if pd.api.types.is_numeric_dtype(series.dtype):
        return "numeric", None
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return "datetime", pd.to_datetime(series, errors="coerce", utc=True)

    values = series.dropna()
    if values.empty:
        return "unknown", None
    normalized = values.astype(str).str.strip().str.lower()
    bool_tokens = {"true", "false", "yes", "no", "y", "n"}
    if normalized.nunique() <= 2 and set(normalized.unique()).issubset(bool_tokens):
        return "boolean", None

    parsed = _datetime_values(values)
    if float(parsed.notna().mean()) >= DATETIME_PARSE_THRESHOLD:
        full_parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns, UTC]")
        full_parsed.loc[values.index] = parsed
        return "datetime", full_parsed

    lengths = values.astype(str).str.len()
    if float(lengths.median()) >= TEXT_MEDIAN_LENGTH_THRESHOLD:
        return "text", None
    return "categorical", None


def _numeric_summary(series: pd.Series) -> tuple[dict[str, Any] | None, int]:
    numeric = pd.to_numeric(series, errors="coerce")
    raw = numeric.to_numpy(dtype=float, na_value=np.nan)
    finite_mask = np.isfinite(raw)
    values = raw[finite_mask]
    non_finite_count = int((~finite_mask & ~np.isnan(raw)).sum())
    if values.size == 0:
        return None, non_finite_count

    # Scaling first keeps summary operations finite for large, finite input values.
    scale = float(np.max(np.abs(values)))
    scaled = values / scale if scale else values.copy()
    q1_scaled, median_scaled, q3_scaled = np.quantile(scaled, [0.25, 0.5, 0.75])
    iqr_scaled = q3_scaled - q1_scaled
    lower_fence = q1_scaled - IQR_FENCE_MULTIPLIER * iqr_scaled
    upper_fence = q3_scaled + IQR_FENCE_MULTIPLIER * iqr_scaled
    outlier_count = int(((scaled < lower_fence) | (scaled > upper_fence)).sum())
    mean = scale * float(np.mean(scaled)) if scale else 0.0
    std = scale * float(np.std(scaled, ddof=0)) if scale else 0.0
    summary = {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": mean,
        "median": scale * float(median_scaled) if scale else 0.0,
        "std": std,
        "q1": scale * float(q1_scaled) if scale else 0.0,
        "q3": scale * float(q3_scaled) if scale else 0.0,
        "outlier_count": outlier_count,
    }
    if any(not math.isfinite(value) for key, value in summary.items() if key != "outlier_count"):
        raise tabular_models.ModelInputError("Dataset contains numeric values that cannot be summarized safely. Rescale the column and try again.")
    return summary, non_finite_count


def profile_dataframe(dataset_id: str, filename: str, frame: pd.DataFrame) -> dict[str, Any]:
    row_count, column_count = frame.shape
    total_cells = int(row_count * column_count)
    missing_cells = int(frame.isna().sum().sum())
    quality = {
        "duplicate_rows": int(frame.duplicated().sum()),
        "missing_cells": missing_cells,
        "total_cells": total_cells,
        "complete_rows": int(frame.notna().all(axis=1).sum()),
        "missing_percent": _percent(missing_cells, total_cells),
    }

    columns: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    if quality["duplicate_rows"]:
        warnings.append({
            "code": "DUPLICATE_ROWS",
            "severity": "info",
            "message": f"{quality['duplicate_rows']} duplicate row(s) were found.",
            "columns": [],
        })

    for name in frame.columns:
        series = frame[name]
        missing_count = int(series.isna().sum())
        distinct_count = int(series.nunique(dropna=True))
        non_missing_count = row_count - missing_count
        distinct_percent = _percent(distinct_count, non_missing_count)
        inferred_type, parsed_dates = _infer_type(series)
        non_finite_count = 0
        column: dict[str, Any] = {
            "name": str(name),
            "dtype": str(series.dtype),
            "inferred_type": inferred_type,
            "missing_count": missing_count,
            "missing_percent": _percent(missing_count, row_count),
            "distinct_count": distinct_count,
            "distinct_percent": distinct_percent,
            "is_constant": non_missing_count > 0 and distinct_count == 1,
            "non_finite_count": 0,
            "numeric_summary": None,
            "categorical_summary": None,
            "datetime_summary": None,
            "text_summary": None,
        }

        if non_missing_count == 0:
            warnings.append({
                "code": "ALL_MISSING",
                "severity": "warning",
                "message": f"Column '{name}' has no non-missing values.",
                "columns": [str(name)],
            })
        elif column["is_constant"]:
            warnings.append({
                "code": "CONSTANT_COLUMN",
                "severity": "warning",
                "message": f"Column '{name}' has only one distinct non-missing value.",
                "columns": [str(name)],
            })
        if row_count and column["missing_percent"] >= HIGH_MISSINGNESS_THRESHOLD * 100:
            warnings.append({
                "code": "HIGH_MISSINGNESS",
                "severity": "warning",
                "message": f"Column '{name}' is at least 50% missing.",
                "columns": [str(name)],
            })

        if inferred_type == "numeric":
            column["numeric_summary"], non_finite_count = _numeric_summary(series)
            column["non_finite_count"] = non_finite_count
            if non_finite_count:
                warnings.append({
                    "code": "NON_FINITE_NUMERIC",
                    "severity": "warning",
                    "message": f"Column '{name}' contains non-finite numeric values; numeric summaries exclude them.",
                    "columns": [str(name)],
                })
            if column["numeric_summary"] and column["numeric_summary"]["outlier_count"]:
                warnings.append({
                    "code": "IQR_OUTLIERS",
                    "severity": "info",
                    "message": f"Column '{name}' has values beyond the 1.5 × IQR fences.",
                    "columns": [str(name)],
                })
        elif inferred_type in {"categorical", "boolean"}:
            category_values = series.dropna().astype(str)
            category_ids = {value: identity for identity, value in enumerate(category_values.drop_duplicates())}
            counts = category_values.value_counts().head(CATEGORICAL_FREQUENCY_LIMIT)
            column["categorical_summary"] = {
                "top_values": [
                    {
                        "value": str(value)[:CATEGORICAL_VALUE_LENGTH_LIMIT],
                        "category_id": category_ids[str(value)],
                        "value_truncated": len(str(value)) > CATEGORICAL_VALUE_LENGTH_LIMIT,
                        "count": int(count),
                        "percent": _percent(int(count), non_missing_count),
                    }
                    for value, count in counts.items()
                ],
            }
            if distinct_count >= HIGH_CARDINALITY_MIN_DISTINCT and distinct_percent >= HIGH_CARDINALITY_THRESHOLD * 100:
                warnings.append({
                    "code": "HIGH_CARDINALITY",
                    "severity": "info",
                    "message": f"Column '{name}' has at least 20 distinct values and at least 90% distinctness.",
                    "columns": [str(name)],
                })
        elif inferred_type == "datetime" and parsed_dates is not None:
            valid_dates = parsed_dates.dropna()
            if not valid_dates.empty:
                column["datetime_summary"] = {
                    "earliest": valid_dates.min().isoformat(),
                    "latest": valid_dates.max().isoformat(),
                }
        elif inferred_type == "text":
            lengths = series.dropna().astype(str).str.len()
            column["text_summary"] = {"median_length": float(lengths.median()), "max_length": int(lengths.max())}

        columns.append(column)

    response = {
        "dataset_id": dataset_id,
        "filename": filename,
        "row_count": int(row_count),
        "column_count": int(column_count),
        "quality": quality,
        "columns": columns,
        "warnings": warnings,
    }
    return DatasetIntelligenceResponse.model_validate(response).model_dump(mode="json")


def analyze_dataset(dataset_id: str, owner_id: str) -> dict[str, Any]:
    frame, filename = tabular_models.get_dataset_snapshot(dataset_id, owner_id)
    return profile_dataframe(dataset_id, filename, frame)
