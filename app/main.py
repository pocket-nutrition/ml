import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.model import get_model, load_model
from app.router import router

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(title="pocket-nutrition-ml", version="2.0.0", lifespan=lifespan)
app.include_router(router)


@app.get("/health")
def health() -> dict:
    """Always 200 while the process runs, so the liveness and readiness probes and Compose's
    depends_on keep working before ingest has trained a first model. The body says whether a model
    is loaded: without one, /predict returns no nutrients, and the status page (which checks
    `status == ok`) must turn red rather than stay green."""
    if get_model() is None:
        return {"status": "no_model", "model_loaded": False}
    return {"status": "ok", "model_loaded": True}
