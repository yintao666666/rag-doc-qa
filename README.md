# RAG 私有文档问答

LangChain + 本地 Chroma + Ollama 或 OpenAI 兼容接口 + FastAPI SSE 流式回答。

## 准备

```powershell
cd "c:\Users\27993\Desktop\项目1"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

本地模型（默认）：

```powershell
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

改用远程接口时，在 `.env` 里设置 `LLM_PROVIDER=openai`，并填写 `OPENAI_API_KEY` 和 `OPENAI_BASE_URL`。对话模型和向量模型必须成对，换过模型后要重新入库。

## 运行

把 `.md` / `.txt` 放到 `data/docs`，然后：

```powershell
python -m app.ingest
uvicorn app.main:app --reload
```

- `POST /ingest`：重建向量库
- `POST /chat`：SSE 流式问答，事件类型为 `sources`、`token`、`done`
- 交互文档：http://127.0.0.1:8000/docs

```powershell
curl.exe -N -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d "{\"question\":\"年假有几天？\"}"
```
