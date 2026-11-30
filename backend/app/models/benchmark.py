from datetime import datetime
from typing import Any, Optional

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


class BenchmarkRun(Base):
    __tablename__ = "benchmark_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(150))
    provider: Mapped[str] = mapped_column(String(30))
    dataset_size: Mapped[int] = mapped_column(Integer)
    vector_dimension: Mapped[int] = mapped_column(Integer)
    metric: Mapped[str] = mapped_column(String(20))
    index_type: Mapped[Optional[str]] = mapped_column(String(30))
    index_params: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    # CPU, RAM, OS, library versions: results are meaningless without these.
    hardware_info: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    repetitions: Mapped[int] = mapped_column(Integer, default=3)
    top_k: Mapped[int] = mapped_column(Integer, default=10)
    status: Mapped[str] = mapped_column(String(20), default="pending")
    error_message: Mapped[Optional[str]] = mapped_column(Text)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    results: Mapped[list["BenchmarkResult"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class BenchmarkResult(Base):
    """One measured value, e.g. ("avg_query_latency", 1.8, "ms")."""

    __tablename__ = "benchmark_results"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(
        ForeignKey("benchmark_runs.id", ondelete="CASCADE"), index=True
    )
    metric_name: Mapped[str] = mapped_column(String(50))
    value: Mapped[float] = mapped_column(Float)
    unit: Mapped[str] = mapped_column(String(20))
    repetition: Mapped[Optional[int]] = mapped_column(Integer)
    extra: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)

    run: Mapped["BenchmarkRun"] = relationship(back_populates="results")