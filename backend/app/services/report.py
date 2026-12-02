from pydantic import BaseModel, Field, field_validator


class ReportRequest(BaseModel):
    title: str = Field(default="VectorVerse experiment report", min_length=1, max_length=200)
    notes: str = Field(default="", max_length=5000)
    run_ids: list[int] = Field(min_length=1, max_length=20)

    @field_validator("run_ids")
    @classmethod
    def unique_positive(cls, value: list[int]) -> list[int]:
        if len(set(value)) != len(value):
            raise ValueError("Each run can be selected only once.")
        if any(v < 1 for v in value):
            raise ValueError("Run ids must be positive.")
        return value