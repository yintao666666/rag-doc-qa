"""检索增强生成（RAG）核心：检索相关片段 -> 拼上下文 -> 调用大模型 -> 流式输出。"""

from collections.abc import AsyncIterator
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from app.config import settings
from app.llm import get_chat_model, get_embeddings

# 提示词模板：system 约束“只依据资料回答”，human 里填入检索到的资料和用户问题
PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是私有文档问答助手。只根据资料回答；资料没有的内容就回答“资料中没有提到”，不要编造。",
        ),
        (
            "human",
            "资料：\n{context}\n\n问题：{question}",
        ),
    ]
)


def get_vectorstore() -> Chroma:#获取向量库
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
    )


def format_docs(docs: list[Document]) -> str:
    """把检索结果拼成一段文本，每段前面标上来源文件名，方便模型引用。"""
    blocks = []
    for doc in docs:
        # metadata 里存的是完整路径，这里只取文件名，回答里更简洁
        name = Path(str(doc.metadata.get("source", "unknown"))).name
        blocks.append(f"[来源: {name}]\n{doc.page_content}")
    return "\n\n".join(blocks)


def source_payload(docs: list[Document]) -> list[dict]:
    """构造返回给前端的引用信息：文件名 + 正文前 160 个字符。"""
    payload = []
    for doc in docs:
        payload.append(
            {
                "source": Path(str(doc.metadata.get("source", "unknown"))).name,
                "snippet": doc.page_content[:160],
            }
        )
    return payload


def chunk_text(chunk) -> str:
    """从模型返回的流式分片中取出纯文本。

    不同模型返回的 content 可能是字符串，也可能是 [{"type": "text", "text": ...}]
    这样的列表结构，这里统一转成字符串，避免直接拼接时报错。
    """
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text") or ""))
        return "".join(parts)
    return ""


async def stream_answer(question: str) -> AsyncIterator[dict]:
    """一次完整问答的生成器，依次产出 sources -> token... -> done 事件。"""
    store = get_vectorstore()
    # Top-K 相似度检索：取和问题最相关的 k 个片段
    docs = await store.as_retriever(search_kwargs={"k": settings.top_k}).ainvoke(question)
     #docs是检索完，返回的最相关的k个片段列表
    # 直接打印检索到的 docs 数组
    print("docs =", docs, flush=True)
    # 先告诉前端引用了哪些资料，用户可以在等待回答时先看到来源
    yield {"type": "sources", "sources": source_payload(docs)}
    if not docs:
        yield {"type": "token", "content": "知识库是空的。请先把文档放到 data/docs，再调用 POST /ingest。"}
        yield {"type": "done"}
        return

    # 把资料和问题填进模板，拼成最终发给模型的消息
    messages = PROMPT.invoke({"context": format_docs(docs), "question": question})
    # astream 逐块返回结果，配合前端实现打字机效果
    async for chunk in get_chat_model().astream(messages):
        text = chunk_text(chunk)
        if text:  # 有些分片不含文本（如纯元数据），跳过
            yield {"type": "token", "content": text}
    yield {"type": "done"}
