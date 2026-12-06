from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from app.config import settings
from app.llm import get_embeddings

_SUFFIXES = {".md", ".txt"}


def load_documents() -> list[Document]:
    docs_dir = settings.docs_dir
    if not docs_dir.exists():
        raise RuntimeError(f"文档目录不存在: {docs_dir}")

    documents: list[Document] = []
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        documents.append(Document(page_content=text, metadata={"source": str(path)}))

    if not documents:
        raise RuntimeError(f"{docs_dir} 里没有 .md / .txt 文档")
    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
    )
    return splitter.split_documents(documents)


def ingest() -> int:
    chunks = split_documents(load_documents())
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    embeddings = get_embeddings()

    store = Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_dir),
    )
    try:
        store.delete_collection()
    except Exception:
        pass

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=settings.collection_name,
        persist_directory=str(settings.chroma_dir),
    )
    return len(chunks)


if __name__ == "__main__":
    count = ingest()
    print(f"已写入 {count} 个片段 -> {settings.chroma_dir}")
