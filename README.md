# AgenticOCR - FastAPI Agentic OCR

[![Python](https://img.shields.io/badge/python-3.9%20|%203.10%20|%203.11-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-🕸️-purple)](https://langchain-ai.github.io/langgraph/)

A **production-grade REST API** that performs **Optical Character Recognition (OCR)** on PDFs, images, DOCX, and text files using an **agentic workflow** powered by LangGraph.

Two OCR engines — a **local CPU-based ONNX/Doctr** pipeline and a **cloud GPT-4o Vision** engine — are orchestrated by a langGraph agent that intelligently routes requests based on document type.

---

## Architecture

```
POST /ocr  ──►  LangGraph Agent
                   │
          ┌────────┴────────┐
          ▼                 ▼
   ┌─────────────┐   ┌─────────────┐
   │  ONNX/Doctr │   │ GPT-4o Vis. │
   │  (Local CPU) │   │  (Cloud)    │
   └──────┬──────┘   └──────┬──────┘
          │                 │
          └────────┬────────┘
                   ▼
          ┌────────────────┐
          │ Normalized     │
          │ Output (JSON)  │
          └────────────────┘
```

- **Decision Agent** — Routes to GPT-4o or ONNX based on document flags (`vision_model`, `scanned_document`) with an optional LLM-based fallback
- **Preprocess Agent** — Placeholder for future enhancement
- **OCR Agents** — Two parallel processing branches, one per engine
- **Normalize Step** — Unifies both engine outputs into a single JSON schema

---

## Features

- **Dual OCR Engines** — Local ONNX/Doctr (CPU) for speed + Cloud GPT-4o Vision for accuracy on complex layouts
- **Local-First Design** — Toggle between local filesystem and Azure Blob Storage via `STORAGE_BACKEND=local|azure`
- **Local Filesystem Cache** — OCR results cached on disk when not using Azure (`cache/ocr_cache/`)
- **Agentic Routing** — LangGraph state machine decides which engine to use per request
- **Multi-format Support** — PDF, JPG, PNG, DOCX, TXT
- **PDF Orientation Correction** — Auto-detects and rotates pages via Tesseract OSD
- **Parallel Processing** — Thread pool for concurrent page processing
- **FastAPI REST API** — Swagger at `/docs`, health check at `/health`
- **Docker Support** — Containerized deployment ready

---

## Quick Start

```bash
# Clone
git clone <repo-url>
cd agenticocr

# Setup virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Run server
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

> **Full setup instructions** — including Tesseract installation, environment variables, and API examples — see **[RUNNER.md](./RUNNER.md)**.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/ocr` | OCR a document (JSON body with `file_path` or multipart upload) |
| `GET`  | `/health` | Health check |
| `GET`  | `/ready` | Readiness check |

### Example Request (Local File)

```json
{
  "input": {
    "file_path": "/home/user/documents/invoice.pdf",
    "options": {
      "vision_model": "false",
      "scanned_document": "false"
    }
  }
}
```

### Example Request (Azure Blob Storage)

```json
{
  "input": {
    "file_path": "https://storage.blob.core.windows.net/container/doc.pdf",
    "options": {
      "vision_model": "false",
      "scanned_document": "false"
    }
  }
}
```

### Example Response

```json
{
  "filename": "doc.pdf",
  "file_path": "/tmp/...",
  "full_text": "Extracted text content...",
  "status": "success",
  "cached": false,
  "engine": "onnx"
}
```

---

## Project Structure

```
├── main.py                 # FastAPI app (endpoints, lifespan)
├── agent_state.py          # LangGraph state schema
├── agent_tools.py          # LangGraph agent nodes
├── ocr_workflow.py         # LangGraph state graph
├── requirements.txt        # Python dependencies
├── Dockerfile              # Container build
├── .env.example            # Environment variable template
├── .gitignore              # Ignored files (cache/, .env, etc.)
├── RUNNER.md               # Local setup guide
│
└── app/
    ├── gpt_4o_ocr.py       # GPT-4o Vision OCR engine
    ├── ocr_engine.py       # ONNX/Doctr OCR engine
    ├── models/             # Document type processors
    ├── utils/
    │   ├── cache.py        # LocalFileCache + AzureBlobCache backends
    │   ├── settings.py     # Doctr config & output dir
    │   └── ...
    ├── vision_model/       # Tesseract orientation correction
    └── worker/             # ONNX OCR worker
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| API Framework | FastAPI + Uvicorn |
| Agent Orchestration | LangGraph |
| Local OCR | python-doctr, ONNX Runtime (CPU) |
| Cloud OCR | Azure OpenAI GPT-4o Vision |
| Image Processing | PyMuPDF, Pillow |
| Orientation | PyTesseract |
| File Types | PyMuPDF (PDF), python-docx (DOCX), Pillow (images) |
| Caching | Local filesystem (`local`) or Azure Blob Storage (`azure`) — toggle via `STORAGE_BACKEND` |

---

## Local-First Mode

Since the refactor to support `STORAGE_BACKEND=local`, the **ONNX/Doctr engine** can operate entirely offline:

- **Local file paths** — Pass a filesystem path as `file_path`; the engine reads it directly
- **Local caching** — Results are cached in `cache/ocr_cache/` (pickle files), no Azure needed
- **No cloud required** — The ONNX pipeline (Python-doctr + ONNX Runtime) runs on CPU
- **Tesseract path** — Set `TESSERACT_CMD` in your `.env` if Tesseract isn't in your `PATH`

Set `STORAGE_BACKEND=azure` in your `.env` to fall back to Azure Blob Storage for file retrieval and caching.

> **Note:** The **GPT-4o Vision** engine and the **LLM decision agent** always need Azure OpenAI credentials regardless of the `STORAGE_BACKEND` setting.

---

## Cloud Dependencies

When using Azure mode (`STORAGE_BACKEND=azure`), these services are used:
- **Azure Blob Storage** — File retrieval + OCR result caching
- **Azure OpenAI** — GPT-4o Vision OCR engine + optional LLM-based routing
