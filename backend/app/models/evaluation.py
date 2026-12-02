from sqlalchemy import JSON, Column, DateTime, Float, ForeignKey, Integer, String, func
from sqlalchemy.orm import relationship

# Use the SAME Base import as models/document.py.
from app.database.base import Base


class EvalSet(Base):
    __tablename__ = "eval_sets"

    id = Column(Integer, primary_key=True)
    name = Column(String(100), nullable=False, unique=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    cases = relationship(
        "EvalCase", cascade="all, delete-orphan", order_by="EvalCase.id"
    )
    runs = relationship(
        "EvalRun", cascade="all, delete-orphan", order_by="EvalRun.id.desc()"
    )


class EvalCase(Base):
    __tablename__ = "eval_cases"

    id = Column(Integer, primary_key=True)
    eval_set_id = Column(
        Integer, ForeignKey("eval_sets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    question = Column(String(500), nullable=False)
    expected_phrase = Column(String(200), nullable=False)


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id = Column(Integer, primary_key=True)
    eval_set_id = Column(
        Integer, ForeignKey("eval_sets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    provider = Column(String(20), nullable=False)
    index_name = Column(String(50), nullable=False)
    model_id = Column(String(200), nullable=False)
    k = Column(Integer, nullable=False)
    case_count = Column(Integer, nullable=False)
    hit_at_1 = Column(Float, nullable=False)
    hit_at_k = Column(Float, nullable=False)
    mrr = Column(Float, nullable=False)
    avg_search_ms = Column(Float, nullable=False)
    details = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)