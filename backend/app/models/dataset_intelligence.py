import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class FiniteResponseModel(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)


class NumericSummary(FiniteResponseModel):
    min: float
    max: float
    mean: float
    median: float
    std: float = Field(ge=0)
    q1: float
    q3: float
    outlier_count: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_ordered_statistics(self):
        if not (self.min <= self.q1 <= self.median <= self.q3 <= self.max):
            raise ValueError("Numeric summary quantiles must be ordered within the minimum and maximum.")
        return self


class CategoricalFrequency(FiniteResponseModel):
    value: str = Field(max_length=120)
    category_id: int = Field(ge=0)
    value_truncated: bool
    count: int = Field(ge=1)
    percent: float = Field(ge=0, le=100)


class CategoricalSummary(FiniteResponseModel):
    top_values: list[CategoricalFrequency] = Field(max_length=5)

    @model_validator(mode="after")
    def validate_category_identities(self):
        identities = [item.category_id for item in self.top_values]
        if len(set(identities)) != len(identities):
            raise ValueError("Categorical frequency identities must be unique.")
        return self


class TextSummary(FiniteResponseModel):
    median_length: float = Field(ge=0)
    max_length: int = Field(ge=0)


class DatetimeSummary(FiniteResponseModel):
    earliest: str
    latest: str


class DatasetColumnIntelligence(FiniteResponseModel):
    name: str
    dtype: str
    inferred_type: Literal["numeric", "categorical", "boolean", "datetime", "text", "unknown"]
    missing_count: int = Field(ge=0)
    missing_percent: float = Field(ge=0, le=100)
    distinct_count: int = Field(ge=0)
    distinct_percent: float = Field(ge=0, le=100)
    is_constant: bool
    non_finite_count: int = Field(ge=0)
    numeric_summary: NumericSummary | None = None
    categorical_summary: CategoricalSummary | None = None
    datetime_summary: DatetimeSummary | None = None
    text_summary: TextSummary | None = None

    @model_validator(mode="after")
    def validate_summary_matches_type(self):
        expected = {
            "numeric": "numeric_summary",
            "categorical": "categorical_summary",
            "boolean": "categorical_summary",
            "datetime": "datetime_summary",
            "text": "text_summary",
        }.get(self.inferred_type)
        present = [
            name for name in ("numeric_summary", "categorical_summary", "datetime_summary", "text_summary")
            if getattr(self, name) is not None
        ]
        if expected is None and present:
            raise ValueError("Unknown columns cannot contain typed summaries.")
        if expected is not None and present and present != [expected]:
            raise ValueError("Column summary must match the inferred column type.")
        if expected is not None and self.distinct_count > 0 and self.non_finite_count == 0 and not present:
            raise ValueError("A column with usable values must include its typed summary.")
        if self.is_constant != (self.distinct_count == 1):
            raise ValueError("is_constant must match whether exactly one distinct value is present.")
        return self


class DatasetQualitySummary(FiniteResponseModel):
    duplicate_rows: int = Field(ge=0)
    missing_cells: int = Field(ge=0)
    total_cells: int = Field(ge=0)
    complete_rows: int = Field(ge=0)
    missing_percent: float = Field(ge=0, le=100)


class DatasetIntelligenceWarning(FiniteResponseModel):
    code: Literal[
        "DUPLICATE_ROWS",
        "ALL_MISSING",
        "CONSTANT_COLUMN",
        "HIGH_MISSINGNESS",
        "HIGH_CARDINALITY",
        "IQR_OUTLIERS",
        "NON_FINITE_NUMERIC",
    ]
    severity: Literal["info", "warning"]
    message: str
    columns: list[str]


class DatasetIntelligenceResponse(FiniteResponseModel):
    dataset_id: str
    filename: str
    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)
    quality: DatasetQualitySummary
    columns: list[DatasetColumnIntelligence]
    warnings: list[DatasetIntelligenceWarning]

    @model_validator(mode="after")
    def validate_dimensions(self):
        if self.column_count != len(self.columns):
            raise ValueError("column_count must match the columns list.")
        if self.quality.total_cells != self.row_count * self.column_count:
            raise ValueError("total_cells must match the dataset dimensions.")
        if self.quality.complete_rows > self.row_count or self.quality.duplicate_rows > max(self.row_count - 1, 0):
            raise ValueError("Quality row counts cannot exceed row_count.")
        expected_missing_percent = (self.quality.missing_cells * 100 / self.quality.total_cells) if self.quality.total_cells else 0.0
        if not math.isclose(self.quality.missing_percent, expected_missing_percent, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("missing_percent must match missing_cells and total_cells.")
        if sum(column.missing_count for column in self.columns) != self.quality.missing_cells:
            raise ValueError("Column missing counts must sum to quality.missing_cells.")
        if any(column.missing_count > self.row_count or column.distinct_count > self.row_count for column in self.columns):
            raise ValueError("Column counts cannot exceed row_count.")
        for column in self.columns:
            denominator = self.row_count
            expected_missing = column.missing_count * 100 / denominator if denominator else 0.0
            non_missing = self.row_count - column.missing_count
            expected_distinct = column.distinct_count * 100 / non_missing if non_missing else 0.0
            if not math.isclose(column.missing_percent, expected_missing, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError("Column missing_percent must match missing_count and row_count.")
            if not math.isclose(column.distinct_percent, expected_distinct, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError("Column distinct_percent must match distinct_count and non-missing rows.")
        return self
