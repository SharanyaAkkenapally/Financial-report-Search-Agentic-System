from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str = ""
    google_api_key: str = ""  # kept for backward compat with .env
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    mlflow_tracking_uri: str = "http://localhost:5000"

    # Qdrant collection
    collection_name: str = "bmo_mda"
    embedding_dim: int = 1536

    # Chunking
    chunk_size_tokens: int = 512
    chunk_overlap_tokens: int = 50

    # Paths
    pdf_path: str = "data/bmo_ar2025_MDA.pdf"
    manifest_path: str = "data/sections_manifest.json"

    class Config:
        env_file = ".env"


settings = Settings()
