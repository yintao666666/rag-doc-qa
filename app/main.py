"""FastAPI 入口：提供演示页面、健康检查、重建索引、流式问答四个接口。"""

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.ingest import ingest
from app.rag import stream_answer

app = FastAPI(title="RAG 私有文档问答")

# 项目根目录，用来定位 demo.html
ROOT = Path(__file__).resolve().parent.parent


@app.get("/", include_in_schema=False)
def index():
    """返回本地演示页面，页面通过 /chat 走同源请求。"""
    return FileResponse(ROOT / "demo.html")



class ChatRequest(BaseModel):
    """问答请求体：question 至少 1 个字符，空问题会被框架直接拒绝（422）。"""

    question: str = Field(min_length=1)


@app.get("/health")
def health():
    """健康检查，用来确认服务和端口是否正常。"""
    return {"ok": True}


@app.post("/ingest")
def ingest_endpoint():
    """全量重建向量库。属于耗时操作，放在普通同步函数里由线程池执行，不阻塞事件循环。"""
    try:
        count = ingest()
    except Exception as exc:
        # 把内部异常转成 500 + 可读信息，方便调用方排查
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"chunks": count}


@app.post("/chat")
async def chat(body: ChatRequest):
    """流式问答，按 SSE（text/event-stream）格式持续推送事件。"""

    async def events():
        """把 rag.stream_answer 产出的字典逐条序列化成 SSE 的 data 行。"""
        try:
            async for event in stream_answer(body.question):
                # ensure_ascii=False 让中文原样输出；结尾两个换行是 SSE 的事件分隔符
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:
            # 流一旦开始就无法再改 HTTP 状态码，只能把错误当成一个事件推回去
            payload = {"type": "error", "content": str(exc)}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        # 关闭缓存和 Nginx 缓冲，否则流式内容会被攒起来一次性返回
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    # 直接 python -m app.main 也能启动，方便本地调试
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
