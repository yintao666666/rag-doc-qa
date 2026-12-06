import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ingest import ingest
from app.rag import stream_answer

app = FastAPI(title="RAG 私有文档问答")


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/ingest")
def ingest_endpoint():
    try:
        count = ingest()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"chunks": count}


@app.post("/chat")
async def chat(body: ChatRequest):
    async def events():
        try:
            async for event in stream_answer(body.question):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:
            payload = {"type": "error", "content": str(exc)}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
