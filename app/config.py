from urllib.parse import urlparse

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    groq_api_key: str
    groq_model: str = "openai/gpt-oss-120b"
    weaviate_url: str = "http://localhost:8080"
    pdf_source_dir: str

    @property
    def weaviate_host(self) -> str:
        return urlparse(self.weaviate_url).hostname or "localhost"

    @property
    def weaviate_port(self) -> int:
        return urlparse(self.weaviate_url).port or 8080


settings = Settings()
