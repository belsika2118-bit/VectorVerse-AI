from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.routes.documents import search_documents
from app.database.session import get_db
from app.schemas.documents import DocSearchRequest
from app.schemas.rag import RagAnswerResponse, RagRequest, RagSource, RagStatus
from app.services import llm_service as llm
from app.services import rag
from app.services.experiment_service import log_experiment

router = APIRouter(prefix="/rag", tags=["RAG"])


@router.get("/status", response_model=RagStatus)
def rag_status():
    return RagStatus(configured=llm.is_configured(), model=llm.model_name())


@router.post("/answer", response_model=RagAnswerResponse)
def answer_question(body: RagRequest, db: Session = Depends(get_db)):
    where = {"doc_id": body.doc_id} if body.doc_id is not None else {}
    # Reuse Phase 11 search: it embeds the question, searches the index and joins PostgreSQL.
    found = search_documents(
        DocSearchRequest(
            provider=body.provider, index_name=body.index_name, query=body.question,
            k=body.k, where=where,
        ),
        db,
    )
    retrieval_ms = round(found.embed_ms + found.search_ms + found.db_ms, 2)

    # Orphans have no document information, so they cannot be cited.
    candidates = [h for h in found.hits if not h.orphan]
    passages = rag.select_passages(
        [(h.document_title or "", h.chunk_index or 0, h.text) for h in candidates]
    )
    system, user = rag.build_prompt(body.question, passages)
    sources = [
        RagSource(
            n=p.n, document_id=h.document_id, document_title=h.document_title,
            chunk_id=h.chunk_id, chunk_index=h.chunk_index, char_start=h.char_start,
            char_end=h.char_end, score=h.score, text=h.text,
        )
        for p, h in zip(passages, candidates)
    ]

    result = RagAnswerResponse(
        question=body.question, mode="retrieve_only", cited=[], sources=sources,
        system_prompt=system, user_prompt=user, retrieval_ms=retrieval_ms,
    )
    if not passages:
        result.note = "No usable chunks were found, so the language model was not called."
        return result
    if not body.use_llm:
        result.note = "Retrieve-only mode: the language model was not called."
        return result
    if not llm.is_configured():
        result.note = "ANTHROPIC_API_KEY is not set, so only retrieval ran."
        return result

    try:
        generated = llm.generate(system, user)
    except llm.LLMError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc

    result.mode = "answer"
    result.answer = generated.text
    result.cited = rag.cited_numbers(generated.text, len(sources))
    result.model = generated.model
    result.input_tokens = generated.input_tokens
    result.output_tokens = generated.output_tokens
    result.llm_ms = generated.ms
    log_experiment(
        db, module="rag", name="Answer question",
        parameters={"provider": body.provider, "index": body.index_name, "k": body.k,
                    "doc_id": body.doc_id, "question": body.question},
        result={"sources": len(sources), "cited": result.cited,
                "input_tokens": generated.input_tokens, "output_tokens": generated.output_tokens},
        duration_ms=retrieval_ms + generated.ms,
    )
    return result