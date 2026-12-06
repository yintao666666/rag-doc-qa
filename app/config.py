"""配置中心：所有运行参数从项目根目录的 .env 读取，代码里统一通过 settings.xxx 访问。"""

from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根目录（app/ 的上一级），用来定位 .env、解析 .env 里的相对路径
ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """字段名的大写形式就是环境变量名，例如 llm_provider 对应 LLM_PROVIDER。"""

    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",  # 从项目根目录的 .env 加载
        env_file_encoding="utf-8",
        extra="ignore",  # .env 里多出来的变量直接忽略，不报错
    )

    # 选择后端：ollama（本地模型）或 openai（任意 OpenAI 兼容接口）
    llm_provider: str

    # 本地 Ollama 相关配置
    ollama_base_url: str
    ollama_model: str
    ollama_embed_model: str

    # OpenAI 兼容接口相关配置，只有 LLM_PROVIDER=openai 时才会用到
    openai_api_key: str = ""
    openai_base_url: str
    openai_model: str
    openai_embed_model: str

    # 数据目录与检索参数
    chroma_dir: Path  # 向量库持久化目录
    docs_dir: Path  # 原始文档目录
    top_k: int  # 每次检索返回的片段数量

    collection_name: str = "docs"  # Chroma 集合名
    chunk_size: int = 350  # 每个文本片段的最大字符数
    chunk_overlap: int = 80  # 相邻片段之间的重叠字符数

    @field_validator("chroma_dir", "docs_dir", mode="before")
    @classmethod
    def resolve_data_dir(cls, value: str | Path) -> Path:
        """把 .env 里的相对路径（如 ./data/docs）转成基于项目根目录的绝对路径。"""
        path = Path(value)
        if not path.is_absolute():
            path = (ROOT / path).resolve()
        return path

    @property
    def provider(self) -> str:
        """统一转小写并去掉首尾空格，避免 .env 里写成 Ollama / OLLAMA 时匹配失败。"""
        return self.llm_provider.strip().lower()


# 全局唯一实例，其他模块直接 from app.config import settings
settings = Settings()
