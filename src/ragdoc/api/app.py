"""FastAPI application factory.

Run with:
    uvicorn ragdoc.api.app:create_app --factory --reload
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from ragdoc import __version__
from ragdoc.api.routes import router
from ragdoc.config import get_settings
from ragdoc.pipeline import RAGPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

STATIC_DIR = Path(__file__).parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load heavy resources (embedding model) once per process, at startup."""
    settings = get_settings()
    app.state.pipeline = RAGPipeline.from_settings(settings)
    app.state.pipeline.store.ensure_collection()
    app.state.settings = settings
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG Doc Assistant",
        description="Talk to your documents — with sources and measurable quality.",
        version=__version__,
        lifespan=lifespan,
    )
    app.include_router(router, prefix="/api")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app
