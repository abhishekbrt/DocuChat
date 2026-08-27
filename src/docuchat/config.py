"""Environment-backed application configuration."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings; every value can use the ``DOCUCHAT_`` prefix."""

    model_config = SettingsConfigDict(env_prefix="DOCUCHAT_", env_file=".env")

    app_name: str = "DocuChat"
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = Field(default=120, ge=20, le=1000)
    chunk_overlap: int = Field(default=25, ge=0, le=500)
    top_k: int = Field(default=4, ge=1, le=20)
    minimum_score: float = Field(default=0.15, ge=-1.0, le=1.0)
    max_upload_mb: int = Field(default=15, ge=1, le=200)

