from sqlalchemy.orm import Session
from fastapi import APIRouter, Depends

from app.api.routes.advanced_search import run_advanced_search
from app.database.session import get_db
from app.schemas.advanced_search import AdvancedSearchRequest
from app.schemas.evaluation import (
    CaseModeResult, CaseResult, EvalRequest, EvalResponse, ModeSummary,
)
from app.services.evaluation_core import first_relevant_rank, is_answerable, summarize_mode
from app.services.experiment_service import log_experiment

router = APIRouter(prefix="/evaluation", tags=["Evaluation"])


@router.post("/retrieval", response_model=EvalResponse)
def evaluate_retrieval(body: EvalRequest, db: Session = Depends(get_db)):
    rows = [
        CaseResult(
            question=c.question, answerable=is_answerable(c.expected_title, c.expected_contains),
            expected_title=c.expected_title, expected_contains=c.expected_contains, results={},
        )
        for c in body.cases
    ]
    summaries: list[ModeSummary] = []
    total_ms = 0.0

    # A database or reranker error stops the whole run with its own message (404, 503, ...).
    for mode in body.modes:
        ranks: list = []
        returned_counts: list[int] = []
        mode_ms = 0.0
        for case, row in zip(body.cases, rows):
            request = AdvancedSearchRequest(
                provider=body.provider, index_name=body.index_name, query=case.question,
                mode=mode, k=body.k, alpha=body.alpha,
                score_threshold=None if mode == "keyword" else body.score_threshold,
                doc_ids=[], keyword_language=body.keyword_language, rerank=body.rerank,
            )
            response = run_advanced_search(request, db, log=False)
            t = response.timings
            mode_ms += t.embed_ms + t.vector_ms + t.keyword_ms + t.db_ms + t.rerank_ms

            pairs = [(h.document_title, h.text) for h in response.hits]
            rank = first_relevant_rank(pairs, case.expected_title, case.expected_contains)
            row.results[mode] = CaseModeResult(
                first_relevant_rank=rank, returned=len(pairs),
                top_title=pairs[0][0] if pairs else None,
            )
            if row.answerable:
                ranks.append(rank)
            else:
                returned_counts.append(len(pairs))

        total_ms += mode_ms
        summaries.append(ModeSummary(
            mode=mode, mean_ms=round(mode_ms / len(body.cases), 2),
            **summarize_mode(ranks, returned_counts),
        ))

    n_answerable = sum(1 for r in rows if r.answerable)
    warnings: list[str] = []
    if n_answerable == 0:
        warnings.append("No answerable questions: Hit@K and MRR are not measured.")
    elif n_answerable < 30:
        warnings.append(
            f"Only {n_answerable} answerable questions: the confidence intervals are wide. "
            "A difference of a few points between modes is probably noise."
        )
    if n_answerable == len(rows):
        warnings.append("No unanswerable questions: the abstain rate is not measured.")
    if body.score_threshold is not None and "hybrid" in body.modes:
        warnings.append(
            "The threshold applies to vector results only. In hybrid mode keyword matches are kept, "
            "so hybrid abstains less than vector."
        )
    if body.rerank:
        warnings.append("Reranking is applied in every mode. The cross-encoder is an English model.")

    log_experiment(
        db, module="evaluation", name="Retrieval evaluation",
        parameters={"provider": body.provider, "index": body.index_name, "modes": body.modes,
                    "k": body.k, "alpha": body.alpha, "threshold": body.score_threshold,
                    "rerank": body.rerank, "cases": len(body.cases)},
        result={s.mode: {"hit_rate": s.hit_rate, "mrr": s.mrr, "abstain_rate": s.abstain_rate}
                for s in summaries},
        duration_ms=total_ms,
    )
    return EvalResponse(
        k=body.k, reranked=body.rerank, score_threshold=body.score_threshold,
        summaries=summaries, cases=rows, warnings=warnings,
    )