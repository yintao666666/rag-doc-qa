from collections.abc import AsyncIterator
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from app.config import settings
from app.llm import get_chat_model, get_embeddings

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


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
    )


def format_docs(docs: list[Document]) -> str:
    blocks = []
    for doc in docs:
        name = Path(str(doc.metadata.get("source", "unknown"))).name
        blocks.append(f"[来源: {name}]\n{doc.page_content}")
    return "\n\n".join(blocks)


def source_payload(docs: list[Document]) -> list[dict]:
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
    store = get_vectorstore()
    docs = await store.as_retriever(search_kwargs={"k": settings.top_k}).ainvoke(question)
    yield {"type": "sources", "sources": source_payload(docs)}

    if not docs:
        yield {"type": "token", "content": "知识库是空的。请先把文档放到 data/docs，再调用 POST /ingest。"}
        yield {"type": "done"}
        return

    messages = PROMPT.invoke({"context": format_docs(docs), "question": question})
    async for chunk in get_chat_model().astream(messages):
        text = chunk_text(chunk)
        if text:
            yield {"type": "token", "content": text}
    yield {"type": "done"}
