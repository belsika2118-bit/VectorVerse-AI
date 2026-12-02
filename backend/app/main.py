from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import (
    advanced_search,
    databases,
    documents,
    embeddings,
    evaluation,
    experiment_history,
    experiments,
    health,
    indexing,
    rag,
    report,
    similarity,
    vectors,
)
from app.core.config import get_settings

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Backend API for VectorVerse AI.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_origin],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api")
app.include_router(vectors.router, prefix="/api")
app.include_router(experiments.router, prefix="/api")
app.include_router(embeddings.router, prefix="/api")
app.include_router(similarity.router, prefix="/api")
app.include_router(databases.router, prefix="/api")
app.include_router(indexing.router, prefix="/api")
app.include_router(documents.router, prefix="/api")
app.include_router(advanced_search.router, prefix="/api")
app.include_router(evaluation.router, prefix="/api")
app.include_router(experiment_history.router, prefix="/api")
app.include_router(report.router, prefix="/api")
app.include_router(rag.router, prefix="/api")


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {"message": f"{settings.app_name} API is running. See /docs."}