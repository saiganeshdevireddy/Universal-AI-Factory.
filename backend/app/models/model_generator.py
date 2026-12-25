from typing import Literal

from pydantic import BaseModel, Field


class TrainModelRequest(BaseModel):
    dataset_id: str = Field(min_length=1, max_length=64)
    target_column: str = Field(min_length=1, max_length=256)
    task: Literal["classification", "regression"]
