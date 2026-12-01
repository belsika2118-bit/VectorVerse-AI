from typing import Annotated

from pydantic import BaseModel, Field, model_validator

MAX_DIMENSIONS = 100

# Each number must be finite and within a sane range. This also prevents
# overflow when we square values.
VectorValue = Annotated[
    float, Field(ge=-1_000_000, le=1_000_000, allow_inf_nan=False)
]
VectorList = Annotated[
    list[VectorValue], Field(min_length=1, max_length=MAX_DIMENSIONS)
]


class SingleVectorRequest(BaseModel):
    vector: VectorList


class TwoVectorRequest(BaseModel):
    a: VectorList
    b: VectorList

    @model_validator(mode="after")
    def dimensions_must_match(self) -> "TwoVectorRequest":
        if len(self.a) != len(self.b):
            raise ValueError(
                f"Vectors must have the same number of dimensions "
                f"(A has {len(self.a)}, B has {len(self.b)})."
            )
        return self


class VectorOperationResponse(BaseModel):
    operation: str
    result: float | list[float]
    steps: list[str]
    explanation: str
    dimensions: int