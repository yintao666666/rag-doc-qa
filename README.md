# RAG 私有文档问答

基于 LangChain + 本地 Chroma + Ollama（或任意 OpenAI 兼容接口）的私有文档问答服务，FastAPI 提供 SSE 流式接口，附带一个可直接使用的网页界面。

## 技术栈

- 应用：Python 3.12、FastAPI、Uvicorn
- RAG：LangChain、Chroma、RecursiveCharacterTextSplitter
- 模型：Ollama（默认 `qwen3.5:4b` 对话 + `bge-m3` 向量），或 OpenAI 兼容接口
- 前端：单文件 `demo.html`，原生 JS 解析 SSE

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

拉取本地模型（默认配置）：

```powershell
ollama pull qwen3.5:4b
ollama pull bge-m3
```

> 国内网络下载可用 `ollama pull bge-m3` 断点续传；向量模型也可换成其他中文模型，但换过之后必须重新入库。

## 入库

把 `.md` / `.txt` 文件放进 `data/docs`（支持子目录），然后：

```powershell
python -m app.ingest
```

或调用接口 `POST /ingest`。每次入库都是全量重建：会先删除旧集合再写入新片段。

## 运行

```powershell
uvicorn app.main:app --reload
```

- 演示页面：http://127.0.0.1:8000/
- 接口文档：http://127.0.0.1:8000/docs
- 健康检查：`GET /health`

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 网页演示界面 |
| GET | `/health` | 健康检查 |
| POST | `/ingest` | 重建向量库，返回片段数 |
| POST | `/chat` | SSE 流式问答 |

`/chat` 请求体：

```json
{"question": "试用期多久？"}
```

响应为 SSE，事件类型：

- `sources`：检索到的引用片段（文件名 + 摘要）
- `token`：模型输出的一小段文字
- `done`：回答结束
- `error`：异常信息

命令行验证：

```powershell
'{"question":"试用期多久？"}' | curl.exe -N -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" --data-binary "@-"
```

## 配置说明

配置在 `.env` 中，字段见 `.env.example`：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` 或 `openai` |
| `OLLAMA_MODEL` | `qwen3.5:4b` | 对话模型 |
| `OLLAMA_EMBED_MODEL` | `bge-m3` | 向量模型 |
| `TOP_K` | `4` | 每次检索返回的片段数 |

切分参数在 `app/config.py`：`chunk_size=350`、`chunk_overlap=80`。

对话模型与向量模型必须来自同一套后端；更换向量模型后旧向量不可复用，必须重新入库。

## 已知限制

- 纯向量 Top-K 召回，没有相似度阈值和 rerank，Top-K 会带入无关片段
- 单机单进程，无并发优化
- 仅支持 `.md` / `.txt`，暂无 PDF / Word 解析
