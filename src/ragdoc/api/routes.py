"""API routes.

Endpoints:
    GET  /api/health     — liveness probe
    GET  /api/stats      — index size + active configuration
    POST /api/documents  — upload & index PDF/TXT/MD files
    POST /api/ask        — question in, grounded answer + citations out
"""

import logging
import shutil
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from ragdoc.ingestion import SUPPORTED_EXTENSIONS
from ragdoc.llm import LLMError
from ragdoc.pipeline import RAGPipeline
from ragdoc.schemas import AskRequest, AskResponse, IngestResponse, StatsResponse

logger = logging.getLogger(__name__)
router = APIRouter()


def _pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/stats", response_model=StatsResponse)
async def stats(request: Request) -> StatsResponse:
    pipeline = _pipeline(request)
    settings = request.app.state.settings
    count = await run_in_threadpool(pipeline.store.count)
    return StatsResponse(
        collection=pipeline.store.collection,
        points_count=count,
        retrieval_mode=pipeline.retrieval_mode,
        top_k=pipeline.top_k,
        reranker_enabled=pipeline.reranker is not None,
        embedding_model=settings.embedding_model,
        llm_provider=settings.llm_provider,
        llm_model=(
            settings.llm_model if settings.llm_provider == "ollama" else settings.openai_model
        ),
    )


@router.post("/documents", response_model=IngestResponse)
async def upload_documents(request: Request, files: list[UploadFile]) -> IngestResponse:
    """Save uploaded files to docs_dir and index them synchronously.

    v1 keeps ingestion synchronous for simplicity; for large corpora this
    becomes a background job (see roadmap).
    """
    pipeline = _pipeline(request)
    docs_dir = Path(request.app.state.settings.docs_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    for file in files:
        if not file.filename:
            continue
        suffix = Path(file.filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported file type {suffix!r}. "
                f"Supported: {sorted(SUPPORTED_EXTENSIONS)}",
            )
        target = docs_dir / Path(file.filename).name  # strip any client-sent path
        with target.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        saved.append(target)

    if not saved:
        raise HTTPException(status_code=400, detail="No files provided")

    total_chunks = 0
    for path in saved:
        # Embedding is CPU-bound -> run in a worker thread so the event
        # loop (and /health) stays responsive during indexing.
        total_chunks += await run_in_threadpool(pipeline.ingest_path, path)

    return IngestResponse(files=[p.name for p in saved], chunks_indexed=total_chunks)


@router.post("/ask", response_model=AskResponse)
async def ask(request: Request, body: AskRequest) -> AskResponse:
    pipeline = _pipeline(request)
    try:
        return await run_in_threadpool(pipeline.ask, body.question, body.top_k)
    except LLMError as exc:
        # Surface backend problems as 503 with an actionable message
        # instead of a generic 500.
        raise HTTPException(status_code=503, detail=str(exc)) from exc
