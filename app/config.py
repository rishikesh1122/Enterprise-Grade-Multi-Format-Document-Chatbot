"""Application configuration via environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "RAG-Multi-Doc-Chatbot"
    app_env: Literal["development", "staging", "production"] = "development"
    debug: bool = False
    api_prefix: str = "/api/v1"
    log_level: str = "INFO"

    host: str = "0.0.0.0"
    port: int = 8000

    openai_api_key: str = ""
    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4o-mini"

    cohere_api_key: str = ""
    cohere_embedding_model: str = "embed-english-v3.0"

    anthropic_api_key: str = ""
    anthropic_chat_model: str = "claude-3-5-haiku-latest"

    pinecone_api_key: str = ""
    pinecone_index_name: str = "rag-multi-doc"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_namespace: str = "default"

    embedding_provider: Literal["openai", "cohere"] = "openai"
    embedding_dimension: int = 1536

    default_llm_tier: Literal["auto", "gpt", "claude", "llama"] = "auto"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 3600
    cache_enabled: bool = True

    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k_retrieval: int = 20
    top_k_rerank: int = 5
    rrf_k: int = 60
    similarity_threshold: float = 0.5

    max_upload_size_mb: int = 50
    upload_dir: Path = Field(default=Path("./data/uploads"))

    metrics_enabled: bool = True

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()
