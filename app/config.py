from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from typing import Optional


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""
    
    APP_NAME: str = "n8n-qdrant-fastapi-bridge"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    
    # Qdrant Configuration
    QDRANT_HOST: str = Field(default="qdrant", description="Qdrant service host or IP")
    QDRANT_PORT: int = Field(default=6333, description="Qdrant REST API port")
    QDRANT_GRPC_PORT: int = Field(default=6334, description="Qdrant gRPC port")
    QDRANT_API_KEY: Optional[str] = Field(default=None, description="Qdrant API Key for secured instances")
    QDRANT_PREFER_GRPC: bool = Field(default=False, description="Use gRPC for faster throughput")
    QDRANT_DEFAULT_COLLECTION: str = Field(default="knowledge_base", description="Default vector collection name")
    
    # Embedding Configuration
    EMBEDDING_PROVIDER: str = Field(default="fastembed", description="fastembed | openai | passthrough")
    EMBEDDING_MODEL: str = Field(default="BAAI/bge-small-en-v1.5", description="Default embedding model")
    EMBEDDING_DIMENSION: int = Field(default=384, description="Vector dimension size")
    OPENAI_API_KEY: Optional[str] = Field(default=None, description="OpenAI API key if provider is openai")
    
    # Security & Bridge Authentication
    API_BEARER_TOKEN: Optional[str] = Field(default=None, description="Bearer token to authenticate n8n requests")
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
