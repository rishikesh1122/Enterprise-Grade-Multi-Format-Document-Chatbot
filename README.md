# RAG Multi-Format Document Chatbot

Enterprise-grade Retrieval-Augmented Generation (RAG) chatbot that lets you upload **PDF**, **DOCX**, and **XLSX** documents and ask questions grounded in your files. Includes a React web UI, FastAPI backend, hybrid retrieval (RRF + cross-encoder re-ranking), tiered LLM routing, and production deployment tooling.

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [How to Run](#how-to-run)
- [Using the Web UI](#using-the-web-ui)
- [API Reference](#api-reference)
- [LLM & Embeddings](#llm--embeddings)
- [Docker & Kubernetes](#docker--kubernetes)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Production Recommendations](#production-recommendations)

---

## Features

| Area | Details |
|------|---------|
| **Document formats** | PDF, DOCX, XLSX |
| **PDF parsing** | pypdf → PyMuPDF fallback → OCR (Tesseract) for scanned/image PDFs |
| **Processing** | spaCy + NLTK cleaning, LangChain recursive chunking |
| **Embeddings** | OpenAI, Cohere, or mock embedder (offline dev) |
| **Vector store** | Pinecone (production) or in-memory with disk persistence (local dev) |
| **Retrieval** | Semantic search + keyword overlap + RRF fusion + cross-encoder re-ranking |
| **LLM** | LangChain tiered routing: GPT, Claude, Llama (Ollama) |
| **Web UI** | React + Vite — upload, per-document chat, source citations, metrics |
| **Cache** | Redis (optional) or in-memory fallback |
| **Metrics** | Prometheus + custom RAG metrics (latency, cache hit rate, cost estimates) |

---

## Architecture

```
┌──────────────────┐     ┌─────────────────────────┐     ┌─────────────────┐
│  React Frontend  │────▶│  FastAPI REST API       │────▶│  Vector Store   │
│  (Vite, port     │     │  /api/v1/*              │     │  Pinecone or    │
│   5173 / 8000)   │     └───────────┬─────────────┘     │  in-memory+pkl  │
└──────────────────┘                 │                   └────────┬────────┘
                                     ▼                            │
                    ┌────────────────────────────────┐            │
                    │  Ingestion: Parse → Chunk →    │            │
                    │  Embed → Upsert                │────────────┘
                    └────────────────────────────────┘
                                     │
                                     ▼
                    ┌────────────────────────────────┐
                    │  RAG: Retrieve → RRF → Rerank  │
                    │  → LangChain LLM → Answer      │
                    └────────────────────────────────┘
```

**Request flow**

1. Upload document → background parsing, chunking, embedding, vector upsert
2. Chat query → embed query → semantic + keyword retrieval → RRF merge → cross-encoder rerank
3. Top chunks sent to LLM with system prompt → answer + source citations returned

---

## Prerequisites

| Requirement | Required | Notes |
|-------------|----------|-------|
| **Python 3.11+** | Yes | Backend |
| **Node.js 18+** | Yes | Frontend dev/build |
| **Ollama** | Recommended | Free local LLM (`llama3`, etc.) — no OpenAI key needed |
| **OpenAI / Anthropic / Cohere / Pinecone keys** | Optional | For cloud embeddings & LLMs |
| **Redis** | Optional | Response caching (falls back to in-memory) |
| **Tesseract OCR** | Optional | Only for scanned/image-only PDFs |

### Install Ollama (recommended for local LLM)

1. Download from [ollama.com](https://ollama.com)
2. Pull a model (match `OLLAMA_MODEL` in your `.env`):

```bash
ollama pull llama3:latest
```

3. Verify:

```bash
ollama --version
ollama list
```

### Install Tesseract (optional — scanned PDFs)

Windows: [UB Mannheim Tesseract builds](https://github.com/UB-Mannheim/tesseract/wiki)

---

## Installation

### 1. Clone and enter the project

```bash
cd RAG-MULTI-DOC-CHATBOT
```

### 2. Python backend setup

```bash
# Create virtual environment
python -m venv .venv

# Activate (pick your OS)
.venv\Scripts\activate          # Windows PowerShell / CMD
# source .venv/bin/activate       # Linux / macOS

# Install Python dependencies
pip install -r requirements.txt

# Download spaCy language model (text processing)
python -m spacy download en_core_web_sm
```

### 3. Frontend setup

```bash
cd frontend
npm install
cd ..
```

### 4. Environment configuration

```bash
# Windows
copy .env.example .env

# Linux / macOS
cp .env.example .env
```

Edit `.env` — minimum for **local dev with Ollama**:

```env
APP_ENV=development
DEBUG=true

# Match the model you pulled in Ollama
OLLAMA_MODEL=llama3:latest
OLLAMA_BASE_URL=http://localhost:11434

# Optional: disable Redis if not installed
CACHE_ENABLED=true
```

No API keys are required for basic local use (mock embedder + in-memory vectors + Ollama).

---

## Configuration

All settings use environment variables (see `.env.example`).

| Variable | Default | Description |
|----------|---------|-------------|
| `APP_ENV` | `development` | `development`, `staging`, `production` |
| `DEBUG` | `false` | Enables verbose logging & permissive CORS |
| `API_PREFIX` | `/api/v1` | REST API path prefix |
| `OPENAI_API_KEY` | — | OpenAI embeddings + GPT tier |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | GPT chat model |
| `COHERE_API_KEY` | — | Cohere embeddings |
| `ANTHROPIC_API_KEY` | — | Claude tier |
| `PINECONE_API_KEY` | — | Pinecone vector DB (production) |
| `PINECONE_INDEX_NAME` | `rag-multi-doc` | Pinecone index name |
| `EMBEDDING_PROVIDER` | `openai` | `openai` or `cohere` |
| `EMBEDDING_DIMENSION` | `1536` | Vector dimension |
| `DEFAULT_LLM_TIER` | `auto` | `auto`, `gpt`, `claude`, `llama` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3.2` | Model name in Ollama |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis for caching |
| `CACHE_ENABLED` | `true` | Enable response cache |
| `CACHE_TTL_SECONDS` | `3600` | Cache TTL |
| `CHUNK_SIZE` | `512` | Characters per chunk |
| `CHUNK_OVERLAP` | `64` | Chunk overlap |
| `TOP_K_RETRIEVAL` | `20` | Candidates retrieved before rerank |
| `TOP_K_RERANK` | `5` | Final chunks sent to LLM |
| `RRF_K` | `60` | RRF fusion constant |
| `MAX_UPLOAD_SIZE_MB` | `50` | Max upload file size |
| `UPLOAD_DIR` | `./data/uploads` | Uploaded files directory |
| `METRICS_ENABLED` | `true` | Prometheus metrics endpoint |

**Local data paths**

| Path | Purpose |
|------|---------|
| `data/uploads/` | Uploaded documents + `registry.json` |
| `data/cache/vectors.pkl` | Persisted in-memory vectors (survives restarts) |

---

## How to Run

### Option A — Development (recommended)

Run **API first**, then **frontend**.

**Terminal 1 — Backend API**

```bash
# From project root, with venv activated
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Wait until you see: `Application startup complete`

**Terminal 2 — Frontend dev server**

```bash
cd frontend
npm run dev
```

| URL | Purpose |
|-----|---------|
| **http://localhost:5173** | Web UI (primary) |
| **http://localhost:8000/docs** | Swagger API docs |
| **http://localhost:8000/api/v1/health** | Health check |

The Vite dev server proxies `/api` requests to port 8000.

### Option B — Single server (production build)

Build the frontend and serve everything from FastAPI:

```bash
cd frontend
npm run build
cd ..
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000**

### Option C — Docker

```bash
copy .env.example .env   # Windows
# cp .env.example .env   # Linux/macOS

docker compose -f docker/docker-compose.yml up --build
```

API at **http://localhost:8000** (includes Redis sidecar).

---

## Using the Web UI

1. **Upload** — Drag & drop or click to upload PDF, DOCX, or XLSX (max 50 MB).
2. **Wait for processing** — Status badge shows `pending` → `processing` → `completed` (✓) or `failed` (✗).
3. **Select documents** — Click documents in the sidebar to filter chat to specific files. No selection = search all documents.
4. **Chat** — Type a question or use suggestion chips. Answers include **Sources** with relevance scores.
5. **+ New Chat** — Clears the conversation for the current document selection. Each selection keeps its own chat history.
6. **Controls** — Choose LLM tier (Auto/GPT/Claude/Llama) and Top-K retrieval count.
7. **Metrics bar** — Shows query count, latency, cache hit rate, and estimated cost.

**Tips**

- First Ollama response can take 30–60 seconds; subsequent cached queries are faster.
- Use **+ New Chat** after backend restarts to avoid stale cached answers.
- Scanned/image PDFs require Tesseract OCR; text-based PDFs work out of the box.

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/health` | Health check + service status |
| `GET` | `/api/v1/ready` | Kubernetes readiness probe |
| `POST` | `/api/v1/documents/upload` | Upload document (multipart `file`) |
| `GET` | `/api/v1/documents` | List all documents |
| `GET` | `/api/v1/documents/{id}` | Get document metadata |
| `GET` | `/api/v1/documents/{id}/status` | Ingestion progress |
| `DELETE` | `/api/v1/documents/{id}` | Delete document and vectors |
| `POST` | `/api/v1/chat` | RAG chat query |
| `GET` | `/api/v1/metrics` | RAG performance metrics |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/docs` | OpenAPI / Swagger UI |

### Chat request body

```json
{
  "query": "Summarize the key points",
  "document_ids": ["optional-doc-id"],
  "llm_tier": "auto",
  "top_k": 5,
  "use_cache": true
}
```

### Example: curl

```bash
# Upload
curl -X POST "http://localhost:8000/api/v1/documents/upload" \
  -F "file=@report.pdf"

# List documents
curl "http://localhost:8000/api/v1/documents"

# Chat (all documents)
curl -X POST "http://localhost:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d "{\"query\": \"What are the main topics?\", \"top_k\": 5}"

# Chat (specific document)
curl -X POST "http://localhost:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d "{\"query\": \"Summarize this\", \"document_ids\": [\"YOUR_DOC_ID\"]}"
```

---

## LLM & Embeddings

### LLM tiering (`auto`)

| Tier | When used | Requires |
|------|-----------|----------|
| **Claude** | Long/complex queries (analyze, compare, summarize) | `ANTHROPIC_API_KEY` |
| **GPT** | Medium complexity | `OPENAI_API_KEY` |
| **Llama** | Default for simple queries | Ollama running locally |

Force a tier in the UI or API: `"llm_tier": "llama"`.

### Embeddings

| Mode | When | Quality |
|------|------|---------|
| **OpenAI** | `OPENAI_API_KEY` set | Best |
| **Cohere** | `COHERE_API_KEY` + `EMBEDDING_PROVIDER=cohere` | High |
| **Mock** | No keys (offline dev) | Basic — works for demos |

### Vector store

| Mode | When | Persistence |
|------|------|-------------|
| **Pinecone** | `PINECONE_API_KEY` set | Cloud |
| **In-memory** | No Pinecone key | `data/cache/vectors.pkl` + auto-reindex on startup |

---

## Docker & Kubernetes

### Docker Compose

```bash
docker compose -f docker/docker-compose.yml up --build
```

Services: `api` (port 8000) + `redis` (port 6379).

### Kubernetes

1. Edit secrets in `k8s/deployment.yaml`
2. Deploy:

```bash
kubectl apply -f k8s/deployment.yaml
```

Includes Deployment, Service, PVC, HPA, ConfigMap, and Secrets.

---

## Testing

```bash
# Activate venv first
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=app
```

Tests cover API endpoints, chunking, RRF fusion, and embedders.

---

## Project Structure

```
RAG-MULTI-DOC-CHATBOT/
├── app/
│   ├── main.py                 # FastAPI entry + static frontend serve
│   ├── config.py               # Settings from .env
│   ├── api/routes/             # health, documents, chat endpoints
│   ├── core/
│   │   ├── parsers/            # PDF, DOCX, XLSX extraction
│   │   ├── processing/         # spaCy/NLTK + chunking
│   │   ├── embeddings/         # OpenAI, Cohere, mock
│   │   ├── vectorstore/        # Pinecone + in-memory persistence
│   │   ├── retrieval/          # RRF + cross-encoder reranking
│   │   └── llm/                # LangChain tiered routing
│   ├── services/               # ingestion, RAG, metrics
│   ├── models/                 # Pydantic schemas
│   └── utils/                  # Redis/in-memory cache
├── frontend/                   # React + Vite web UI
│   ├── src/
│   │   ├── api/client.ts       # API client
│   │   ├── components/       # Header, Upload, Chat, Documents
│   │   └── App.tsx
│   └── package.json
├── data/
│   ├── uploads/                # Uploaded files + registry.json
│   └── cache/                  # vectors.pkl persistence
├── docker/                     # Dockerfile + docker-compose.yml
├── k8s/                        # Kubernetes manifests
├── tests/                      # pytest suite
├── requirements.txt
├── .env.example
└── README.md
```

---

## Troubleshooting

| Problem | Cause | Fix |
|---------|-------|-----|
| **"API offline" in UI** | Backend not running or started after frontend | Start API first on port 8000, then refresh UI |
| **Connection refused on :5173** | Vite dev server not running | `cd frontend && npm run dev` |
| **Document upload fails** | Scanned/image PDF with no text | Install Tesseract OCR or use text-based PDF/DOCX |
| **Chat apologizes / no context** | Empty vector store after restart | Restart API (auto-reindexes) or re-upload; use **+ New Chat** |
| **Slow first chat (~60s)** | Ollama cold start | Normal for local LLM; use cache for repeat queries |
| **Redis warnings in logs** | Redis not installed | Safe to ignore — uses in-memory cache |
| **Wrong Ollama model** | `OLLAMA_MODEL` mismatch | Set `OLLAMA_MODEL` to match `ollama list` |
| **ChatOllama import error** | Missing package | `pip install langchain-ollama` |

**Verify stack health**

```bash
curl http://127.0.0.1:8000/api/v1/health
ollama list
```

---

## Production Recommendations

1. **Pinecone** — Set `PINECONE_API_KEY` for scalable vector search
2. **Redis** — Run Redis for shared response caching across workers
3. **API keys** — Use OpenAI/Anthropic for higher-quality embeddings and answers
4. **Kubernetes** — Use `k8s/deployment.yaml` with HPA autoscaling
5. **Monitoring** — Prometheus at `/metrics`, custom RAG metrics at `/api/v1/metrics`
6. **Secrets** — Never commit `.env`; use K8s Secrets or a vault
7. **Tiered LLMs** — Route simple queries to Ollama, complex to Claude/GPT

---

## Future Enhancements

- Agentic RAG with tool use
- Graph RAG for knowledge graph traversal
- Multimodal support (images, charts in PDFs)

---

## License

MIT
