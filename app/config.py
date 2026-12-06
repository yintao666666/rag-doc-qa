from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """运行参数来自项目根目录的 .env，字段名大写即环境变量名。"""

    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str
    ollama_base_url: str
    ollama_model: str
    ollama_embed_model: str

    openai_api_key: str = ""
    openai_base_url: str
    openai_model: str
    openai_embed_model: str

    chroma_dir: Path
    docs_dir: Path
    top_k: int

    collection_name: str = "docs"
    chunk_size: int = 500
    chunk_overlap: int = 80

    @field_validator("chroma_dir", "docs_dir", mode="before")
    @classmethod
    def resolve_data_dir(cls, value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = (ROOT / path).resolve()
        return path

    @property
    def provider(self) -> str:
        return self.llm_provider.strip().lower()


settings = Settings()
