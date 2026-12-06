"""文档入库：读取 data/docs 下的文档，切分成片段后写入 Chroma 向量库。"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from app.config import settings
from app.llm import get_embeddings

# 只处理这两类后缀，其他格式（PDF、图片等）直接跳过
_SUFFIXES = {".md", ".txt"}

# 把文档加入到documents列表中   
def load_documents() -> list[Document]:
    """遍历文档目录，把每个文件读成一个 Document 对象（正文 + 来源路径）。"""
    docs_dir = settings.docs_dir
    if not docs_dir.exists():
        raise RuntimeError(f"文档目录不存在: {docs_dir}")

    # 先收集所有文档，最后统一判断是否一篇都没读到
    documents: list[Document] = [] # 初始化一个空列表，用于存储所有文档
    # rglob("*") 递归遍历所有子目录；sorted 保证每次入库顺序一致，得到路径列表
    for path in sorted(docs_dir.rglob("*")):
        # 跳过目录，以及不在白名单里的文件类型
        if not path.is_file() or path.suffix.lower() not in _SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8").strip()
        # 空文件跳过，避免写入无意义的空片段
        if not text:
            continue       
        documents.append(Document(page_content=text, metadata={"source": str(path)}))
    if not documents:
        raise RuntimeError(f"{docs_dir} 里没有 .md / .txt 文档")
    return documents

# 定义切分函数把文档切分成片段
def chunk_documents(documents: list[Document]) -> list[Document]:
    """把长文档切成小片段：片段太大检索不准，太小则上下文被割裂。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,  # 每个片段的最大字符数
        chunk_overlap=settings.chunk_overlap,  # 相邻片段重复的字符数，避免句子被切断后语义缺失
        # 切分优先级：段落 -> 换行 -> 中文标点 -> 空格 -> 单字符
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
    )
    return splitter.split_documents(documents)

#准备重建向量库
def ingest() -> int:
    chunks = chunk_documents(load_documents())#把文档切分成片段写入
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)#创建向量库目录
    embeddings = get_embeddings()#获取嵌入模型，用于将文本转换为向量表示

# 链接向量库
    store = Chroma(
        collection_name=settings.collection_name, 
        embedding_function=embeddings,#指定向量库的嵌入模型
        persist_directory=str(settings.chroma_dir)#目的是指定向量库的持久化目录，避免每次运行都重新创建
    )
    # 先删掉旧集合，保证向量库内容和当前文档完全一致
    try:
        store.delete_collection()#删除旧集合
        print("旧集合已删除")
# 打印删除旧集合的提示信息
    except Exception:
        pass  
    #防止第一次运行时集合还不存在报错
    
    Chroma.from_documents(
        documents=chunks,#把文档切分成片段写入向量库
        embedding=embeddings,#传入嵌入模型，用于将文本转换为向量表示
        collection_name=settings.collection_name,#向量库集合名称
        persist_directory=str(settings.chroma_dir),#向量库目录
    )
    return len(chunks)
#返回写入的片段数


if __name__ == "__main__":
    # 直接执行 python -m app.ingest 时走这里，方便手动重建索引
    count = ingest()
    print(f"已写入 {count} 个片段 -> {settings.chroma_dir}")
# 打印写入的片段数和向量库目录