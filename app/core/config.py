from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "RAG API"
    DEBUG: bool = False

    DATABASE_URL: str
    NEXTAUTH_INTERNAL_SECRET:str
    JWT_SECRET_KEY:str
    JWT_ALGORITHM:str
    ACCESS_TOKEN_EXPIRE_MINUTES:int
    REFRESH_TOKEN_EXPIRE_DAYS:int
    REFRESH_TOKEN_GRACE_SECONDS: int = 30

    REDIS_HOST:str
    REDIS_PORT:int

    HF_TOKEN:str
    JINA_API_KEY: str = ""

    # Reranking Fallback Configuration
    RERANK_FALLBACK_TO_LOCAL: bool = True
    RERANK_LOCAL_FALLBACK_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Thread Summary & Memory Compaction Configuration
    THREAD_SUMMARY_RECENT_TURNS: int = 8
    THREAD_SUMMARY_TRIGGER_THRESHOLD: int = 8
    THREAD_SUMMARY_MAX_TOKENS: int = 300
    THREAD_SUMMARY_PROVIDER: str = ""
    THREAD_SUMMARY_MODEL: str = ""

    # Logging Configuration
    LOG_LEVEL: str = "INFO"
    LOG_DIR: str = "logs"
    LOG_FILE_MAX_BYTES: int = 10 * 1024 * 1024  # 10 MB
    LOG_FILE_BACKUP_COUNT: int = 5
    LOG_ENABLE_CONSOLE_COLORS: bool = True

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
