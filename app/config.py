import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    dashscope_api_key: str = ""
    docs_folder: str = r"D:\11yuchao\1钉钉\大三下\创新实践\金融监督管理局\test"
    milvus_host: str = "192.168.31.128"
    milvus_port: str = "19530"
    collection_name: str = "finance_regulations_qwen"
    qwen_model: str = "qwen3-32b"
    embedding_model: str = "text-embedding-v2"
    chunk_size: int = 500
    chunk_overlap: int = 50
    default_top_k: int = 5
    upload_dir: str = "data/uploads"
    ocr_languages: str = "ch_sim,en"
    ocr_pdf_dpi: int = 200

    @property
    def milvus_connection_args(self) -> dict:
        return {"host": self.milvus_host, "port": self.milvus_port}

    @property
    def ocr_language_list(self) -> list[str]:
        return [lang.strip() for lang in self.ocr_languages.split(",") if lang.strip()]


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    if settings.dashscope_api_key:
        os.environ["DASHSCOPE_API_KEY"] = settings.dashscope_api_key
    return settings
