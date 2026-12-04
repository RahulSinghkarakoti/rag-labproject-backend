import logging
import os

from dotenv import load_dotenv

load_dotenv()

from arq.connections import RedisSettings

from app.core.config import settings

if settings.HF_TOKEN and "HF_TOKEN" not in os.environ:
    os.environ["HF_TOKEN"] = settings.HF_TOKEN
from app.core.lifespan import resolve_preload_models
from app.core.logging import setup_logging
from app.core.model_config import SUPPORTED_EMBEDDING_MODELS, SUPPORTED_RERANKING_MODELS
from app.rag.embeddings import preload_embedding_models
from app.rag.model_registry import ModelRegistry
from app.rag.reranking import preload_reranking_models
from app.workers import ingest_document

setup_logging()
logger = logging.getLogger("worker")


async def startup(ctx):
    ctx["model_registry"] = ModelRegistry

    embedding_models = resolve_preload_models(
        SUPPORTED_EMBEDDING_MODELS,
        settings.PRELOAD_EMBEDDING_MODELS,
        preload_all=settings.PRELOAD_ALL_MODELS,
    )
    reranking_models = resolve_preload_models(
        SUPPORTED_RERANKING_MODELS,
        settings.PRELOAD_RERANKING_MODELS,
        preload_all=settings.PRELOAD_ALL_MODELS,
    )

    if embedding_models:
        logger.info("[Worker] Preloading embedding models: %s", embedding_models)
        preload_embedding_models(embedding_models)
    else:
        logger.info("[Worker] Skipping embedding model preload (deferred to lazy loading).")

    if reranking_models:
        logger.info("[Worker] Preloading reranking models: %s", reranking_models)
        preload_reranking_models(reranking_models)
    else:
        logger.info("[Worker] Skipping reranking model preload (deferred to lazy loading).")

    logger.info("[Worker] Ready.")


async def shutdown(ctx):
    logger.info("[Worker] Shutting down...")


# ARQ Worker Settings
class WorkerSettings:
    functions = [ingest_document]
    redis_settings = RedisSettings(host=settings.REDIS_HOST, port=settings.REDIS_PORT)
    job_timeout = 1800
    max_jobs = int(os.environ.get("ARQ_MAX_JOBS", 2))

    on_startup = startup
    on_shutdown = shutdown
