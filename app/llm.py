from langchain_core.language_models import BaseChatModel
from langchain_core.embeddings import Embeddings
from app.config import settings


def get_chat_model() -> BaseChatModel:
    """返回用于生成回答的对话模型。"""
    if settings.provider == "ollama":
        # 延迟导入：只用某个后端时才加载它的依赖，启动更快
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0.2,  
            reasoning=False,  
            keep_alive="30m",  
            num_predict=256,  
        )

    if settings.provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("LLM_PROVIDER=openai 时需要设置 OPENAI_API_KEY")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            temperature=0.2,
            streaming=True,  
        )

    raise RuntimeError(f"不支持的 LLM_PROVIDER: {settings.llm_provider}")


def get_embeddings() -> Embeddings:
    """返回用于把文本转成向量的 Embedding 模型。"""
    if settings.provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=settings.ollama_embed_model,
            base_url=settings.ollama_base_url,
        )

    if settings.provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("LLM_PROVIDER=openai 时需要设置 OPENAI_API_KEY")
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=settings.openai_embed_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )

    raise RuntimeError(f"不支持的 LLM_PROVIDER: {settings.llm_provider}")
