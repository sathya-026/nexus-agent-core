from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache

from pydantic import AliasChoices, Field

class Setting(BaseSettings):
    # App
    port: int = 8000
    environment: str = "development"

    frontend_url: str = "http://localhost:5173"

    cors_allowed_origins: list[str] = []

    # Database
    database_url: str
    db_ssl_ca_path: str | None = None

    #redis
    redis_url: str

    # OpenAI
    openai_api_key: str
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"

    # Gemini
    gemini_api_key: str

    # AWS S3
    aws_region: str = "us-east-1"
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    s3_bucket_name: str = "nexus-documents"

    # Vercel Blob
    blob_store_id: str
    blob_read_write_token: str

    # RAG tuning
    chunk_size: int = 400  # tokens
    chunk_overlap: int = 80  # tokens
    rag_top_k: int = 4  # chunks retrieved per query

    # Conversation history sent to the model (estimated tokens). What is stored is not cut.
    history_max_tokens: int = 12_000  # past this, the oldest turns are left out ...
    history_keep_tokens: int = 8_000  # ... until this much is left
    tool_result_max_tokens: int = 2_000  # longer tool results are shortened

    # Background jobs
    run_worker: bool = True
    worker_concurrency: int = 2  # jobs processed at once per process
    chat_recovery_concurrency: int = 2  # interrupted chat turns, on top of the above

    # Internal service auth
    nestjs_url: str = "http://localhost:3001"
    internal_secret: str = "temporary"

    widget_jwt_secret: str
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    encryption_key: str = Field(
        validation_alias=AliasChoices("ENCRYPTION_KEY", "TOOL_HEADER_ENCRYPTION_KEY")
    )

    # MCP
    mcp_internal_secret: str = ""
    mcp_internal_secret_header: str = "x-internal-secret"
    mcp_allow_private_urls: bool = False
    mcp_request_timeout_ms: int = 10_000


# Single instance imported everywhere — settings are read once at startup
@lru_cache
def Settings():
    return Setting()


settings = Settings()
