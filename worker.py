import logging
import os

from dotenv import load_dotenv

load_dotenv()

from arq.connections import RedisSettings

from app.core.config import settings

if settings.HF_TOKEN and "HF_TOKEN" not in os.environ:
    os.environ["HF_TOKEN"] = settings.HF_TOKEN
from app.core.logging import setup_logging
from app.core.redis import close_redis_pool, init_redis_pool
from app.rag.model_registry import ModelRegistry
from app.workers import ingest_document

setup_logging()
logger = logging.getLogger("worker")


async def startup(ctx):
    ctx["model_registry"] = ModelRegistry
    await init_redis_pool()
    logger.info("[Worker] Ready.")


async def shutdown(ctx):
    logger.info("[Worker] Shutting down...")
    await close_redis_pool()


# ARQ Worker Settings
class WorkerSettings:
    functions = [ingest_document]
    redis_settings = RedisSettings(host=settings.REDIS_HOST, port=settings.REDIS_PORT)
    job_timeout = 1800
    max_jobs = int(os.environ.get("ARQ_MAX_JOBS", 2))

    on_startup = startup
    on_shutdown = shutdown
