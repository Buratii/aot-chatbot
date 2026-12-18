from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    openai_api_key: str
    openai_model: str

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )

    openai_embedding_model: str = "text-embedding-3-small"

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "aot_knowledge"

    retrieval_top_k: int = 3
    retrieval_score_threshold: float = 0.4

settings = Settings()