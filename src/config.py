# This file reads value from .env
# It keeps configuration clean and centralized.

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings,SettingsConfigDict

class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8",
        extra="ignore",
        )
    
    #LLM
    GROQ_API_KEY: str = Field(default="")
    GROQ_MODEL: str = Field(default="llama-3.1-8b-instant")
    MAX_OUTPUT_TOKENS: int = Field(default=900)

    # Qdrant
    QDRANT_URL: Optional[str]= Field(default=None)
    QDRANT_API_KEY: Optional[str] = Field(default=None)
    QDRANT_COLLECTION_NAME: str = Field(default="llamaindex_rag_docs")
    QDRANT_BATCH_SIZE: int = Field(default=128)
    QDRANT_TIMEOUT: int = Field(default=60)

    # Embeddings
    EMBED_MODEL_NAME: str = Field(default="BAAI/bge-small-en-v1.5")
    EMBED_CACHE_DIR: str = Field(default=".cache/embeddings")

    # RAG
    DATA_DIR: str = Field(default="data")
    CHUNK_SIZE: int = Field(default=768)
    CHUNK_OVERLAP: int = Field(default=100)
    SIMILARITY_TOP_K: int = Field(default=4)
    SIMILARITY_CUTOFF: float = Field(default=0.35)
    RESPONSE_MODE: str = Field(default="compact")

    # Hybrid retrieval
    ENABLE_HYBRID: bool = Field(default=False)

    # Fallback answer
    NO_ANSWER_TEXT: str = Field(
        default="I don't know from the uploaded documents."
    )
    
    
    
    @property
    def data_path(self) -> Path:
        return Path(self.DATA_DIR)
    
@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    settings = AppSettings()

    settings.data_path.mkdir(parents=True, exist_ok=True)
    Path(settings.EMBED_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(parents=True, exist_ok=True)

    return settings
