from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.routes.advanced_search import advanced_search
from app.database.session import get_db
from app.schemas.rag import RagRequest, RagResponse, RagSource
from app.services.experiment_service import log_experiment
from app.services.llm_service import (
    LlmError, LlmNotConfigured, describe, generate_answer, is_configured,
)
from app.services.rag_core import (
    SYSTEM_PROMPT, build_user_message, clip, extract_citations, fit_count,
)

router = APIRouter(prefix="/rag", tags=["RAG"])


@router.get("/status")
def status():
    return describe()


@router.post("/ask", response_model=RagResponse)
def ask(body: RagRequest, db: Session = Depends(get_db)):
    if not is_configured():
        raise HTTPException(
            status_code=503,
            detail="No language model is configured. Set LLM_MODEL (and the URL or key) in backend/.env, then restart the API.",
        )

    search = advanced_search(body, db)  # Phase 13: hybrid, threshold, filter, rerank
    t = search.timings
    retrieval_ms = round(t.embed_ms + t.vector_ms + t.keyword_ms + t.db_ms + t.rerank_ms, 2)
    usable = [h for h in search.hits if not h.orphan]
    warnings = list(search.warnings)

    if not usable:
        return RagResponse(
            question=body.query, answer=None, sources=[], cited=[], invalid_citations=[],
            no_answer_reason=(
                "No passage passed your search rules (threshold, filter or keyword match), "
                "so the language model was not asked. Relax a rule or index more documents."
            ),
            retrieved=0, used_in_prompt=0, retrieval_ms=retrieval_ms, llm_ms=0.0, warnings=warnings,
        )

    count = fit_count([h.text for h in usable], body.max_context_chars)
    chosen = usable[:count]
    if count < len(usable):
        warnings.append(f"{len(usable) - count} retrieved passage(s) did not fit the context limit and were left out.")
    texts = [clip(h.text, body.max_context_chars) for h in chosen]
    titles = [h.document_title or "unknown" for h in chosen]

    try:
        result = generate_answer(SYSTEM_PROMPT, build_user_message(body.query, list(zip(titles, texts))))
    except LlmNotConfigured as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LlmError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    cited, invalid = extract_citations(result.text, len(chosen))
    if invalid:
        warnings.append(f"The answer cites source number(s) {invalid} that do not exist. Do not trust those claims.")
    if not cited:
        warnings.append("The answer has no valid citation. Treat it with caution, or it may be a refusal.")

    sources = [
        RagSource(n=i, document_id=h.document_id, document_title=titles[i - 1],
                  chunk_index=h.chunk_index, text=texts[i - 1], cited=i in cited)
        for i, h in enumerate(chosen, start=1)
    ]
    log_experiment(
        db, module="rag", name="Ask documents",
        parameters={"provider": body.provider, "index": body.index_name, "question": body.query,
                    "mode": body.mode, "k": body.k, "threshold": body.score_threshold,
                    "rerank": body.rerank, "model": result.model},
        result={"sources": len(chosen), "cited": cited, "invalid": invalid},
        duration_ms=retrieval_ms + result.ms,
    )
    return RagResponse(
        question=body.query, answer=result.text, sources=sources, cited=cited,
        invalid_citations=invalid, retrieved=len(usable), used_in_prompt=len(chosen),
        llm_model=result.model, retrieval_ms=retrieval_ms, llm_ms=round(result.ms, 2), warnings=warnings,
    )