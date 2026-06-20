# RUNNER.md — Local Setup Guide

## What This Project Does

This is a **FastAPI-based OCR service** with an **agentic workflow** (powered by LangGraph) that can extract text from PDFs, images, DOCX, and text files. It has **two OCR engines**:

| Engine | Type | Dependencies |
|--------|------|-------------|
| **ONNX/Doctr** (`app/ocr_engine.py`) | Local CPU | python-doctr, ONNX Runtime, PyMuPDF, Tesseract |
| **GPT-4o Vision** (`app/gpt_4o_ocr.py`) | Cloud (Azure OpenAI) | Azure OpenAI API key, Azure Blob Storage |

The LangGraph workflow uses a **decision agent** to route requests to the appropriate OCR engine based on the document type.

---

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| Python 3.9 – 3.11 | 3.11 recommended (Dockerfile uses 3.11-slim) |
| Tesseract-OCR | Required for PDF orientation detection/correction |
| Git | For cloning the repo |

> **Windows users:** Install Tesseract from [UB-Mannheim's builds](https://github.com/UB-Mannheim/tesseract/wiki).
> Default path: `C:\Program Files\Tesseract-OCR\tesseract.exe`

---

## Step 1: Clone the Repository

```bash
git clone <your-repo-url>
cd agenticocr
```

---

## Step 2: Create and Activate a Virtual Environment

```bash
# Create virtual environment
python -m venv .venv

# Activate
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
```

---

## Step 3: Install Dependencies

### Core Python packages

```bash
pip install -r requirements.txt
```

This installs all dependencies including FastAPI, Uvicorn, LangGraph, ONNX Runtime, python-doctr, PyMuPDF, Tesseract bindings, and others.

### System Dependencies

**Tesseract-OCR** is required for PDF orientation detection.

```bash
# Ubuntu / Debian
sudo apt-get install tesseract-ocr libtesseract-dev

# macOS
brew install tesseract

# Windows
# Download from: https://github.com/UB-Mannheim/tesseract/wiki
```

After installing, set the path via the `TESSERACT_CMD` environment variable in your `.env` file if Tesseract isn't in your system `PATH`:

```env
# Only needed if pytesseract can't find Tesseract automatically
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

> The default fallback path is `C:\Program Files\Tesseract-OCR\tesseract.exe` (Windows). Set `TESSERACT_CMD` to override it.

### Verify PyTorch (for python-doctr)

The ONNX/Doctr engine needs PyTorch. If `pip install -r requirements.txt` doesn't pull it, install it manually:

```bash
# CPU-only (recommended for local)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

---

## Step 4: Environment Configuration

Copy the example file and edit it:

```bash
# macOS / Linux
cp .env.example .env

# Windows (Command Prompt)
copy .env.example .env

# Windows (PowerShell)
Copy-Item .env.example .env
```

Minimal `.env` for **local-only mode** (ONNX/Doctr engine, no cloud services):

```env
STORAGE_BACKEND=local
NUM_WORKERS=4
```

Full `.env` with **Azure fallback** (GPT-4o Vision OCR + Azure Blob caching):

```env
STORAGE_BACKEND=azure
AZURE_STORAGE_CONNECTION_STRING=DefaultEndpointsProtocol=https;AccountName=...;AccountKey=...;EndpointSuffix=core.windows.net
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com
OPENAI_API_VERSION=2024-08-01-preview
NUM_WORKERS=4
```

> **New: `STORAGE_BACKEND=local`** is the default. The ONNX/Doctr engine reads files directly from your local disk and caches results in `cache/ocr_cache/`. No Azure subscription required.
>
> Set `STORAGE_BACKEND=azure` to fall back to Azure Blob Storage for file retrieval and caching. The GPT-4o Vision engine always needs Azure OpenAI credentials regardless of this setting.

---

## Step 5: Run the Server

```bash
# Start the FastAPI server
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The server starts at **http://localhost:8000**.

### Health Check

```bash
curl http://localhost:8000/health
# → {"status": "healthy"}

curl http://localhost:8000/ready
# → {"status": "ready"}
```

---

## Step 6: Make OCR Requests

### Using a Local File Path (recommended for local mode)

```bash
curl -X POST http://localhost:8000/ocr \
  -H "Content-Type: application/json" \
  -d '{
    "input": {
      "file_path": "C:/Users/You/Documents/document.pdf",
      "options": {
        "vision_model": "false",
        "scanned_document": "false"
      }
    }
  }'
```

> The engine checks if `file_path` exists on the local filesystem first. If it does, it processes it directly — no Azure Blob download involved.

### Using Azure Blob Storage Path (STORAGE_BACKEND=azure only)

```bash
curl -X POST http://localhost:8000/ocr \
  -H "Content-Type: application/json" \
  -d '{
    "input": {
      "file_path": "https://yourstorage.blob.core.windows.net/container/folder/document.pdf",
      "options": {
        "vision_model": "false",
        "scanned_document": "false"
      }
    }
  }'
```

### Options Reference

| Option | Values | Description |
|--------|--------|-------------|
| `vision_model` | `"true"` / `"false"` | Force GPT-4o Vision engine |
| `scanned_document` | `"true"` / `"false"` | Force GPT-4o Vision for scanned docs |
| `detect_orientation` | `"True"` / `"False"` | Enable PDF page orientation correction via Tesseract |

---

## Local vs Cloud: What Works Where

| Feature | Local Mode (`STORAGE_BACKEND=local`) | Azure Mode (`STORAGE_BACKEND=azure`) |
|---------|--------------------------------------|--------------------------------------|
| **ONNX/Doctr OCR** | ✅ Fully local (CPU) | ✅ Same |
| **File source** | ✅ Local disk path | ☁️ Azure Blob Storage |
| **OCR cache** | ✅ `cache/ocr_cache/` (local filesystem) | ☁️ Azure Blob Storage |
| **GPT-4o Vision OCR** | ❌ Needs Azure OpenAI keys | ☁️ Azure OpenAI |
| **LLM decision agent** | ❌ Needs Azure OpenAI keys | ☁️ Azure OpenAI |

> **Bottom line:** With `STORAGE_BACKEND=local` and `AZURE_OPENAI_*` variables unset, the ONNX engine works fully offline. Requests that are routed to GPT-4o (via `vision_model: "true"`) will fail — use the ONNX path for local-only operation.

---

## Cache Location (Local Mode)

When `STORAGE_BACKEND=local`, OCR results are cached on disk at:

```
cache/ocr_cache/<md5-hash>.pkl
```

An in-memory LRU cache (50 entries) provides hot-hit speed. Cache files are pickle-serialized dictionaries. To clear the cache:

```bash
# Option 1: Delete the folder
rm -rf cache/ocr_cache

# Option 2: Via API
curl -X POST http://localhost:8000/ocr \
  -H "Content-Type: application/json" \
  -d '{"input": {"cache_command": "clear_all"}}'
```

---

## Project Structure

```
attackontitan-CP-fastapi-agentic/
├── main.py                          # FastAPI app — endpoints: /ocr, /health, /ready
├── agent_state.py                   # LangGraph state schema (OCRState)
├── agent_tools.py                   # LangGraph nodes: decision, preprocess, OCR agents
├── ocr_workflow.py                  # LangGraph state graph builder
├── requirements.txt                 # Python dependencies
├── Dockerfile                       # Container build
├── .env.example                     # Environment variable template
├── .gitignore                       # Ignored files (cache/, .env, etc.)
├── README_AGENTIC.md                # Original documentation
│
└── app/
    ├── __init__.py
    ├── gpt_4o_ocr.py                # GPT-4o Vision OCR engine (cloud)
    ├── ocr_engine.py                # ONNX/Doctr OCR engine (local CPU)
    │
    ├── models/
    │   ├── pdf_processor.py         # PDF → images → OCR
    │   ├── new_pdf_processor.py     # Enhanced PDF processor (orientation + parallel OCR)
    │   ├── docx_processor.py        # DOCX text extraction
    │   ├── new_docx_processor.py    # Enhanced DOCX processor
    │   ├── image_processor.py       # Image OCR
    │   ├── new_image_processor.py   # Enhanced image processor
    │   ├── text_processor.py        # TXT extraction
    │   └── new_text_processor.py    # Enhanced text processor
    │
    ├── utils/
    │   ├── cache.py                 # 🆕 LocalFileCache + AzureBlobCache backends
    │   ├── settings.py              # Doctr config & output directory
    │   ├── file_handler.py          # File saving utility
    │   └── file_utils.py            # File type detection by extension
    │
    ├── vision_model/
    │   └── pytessarect_ocr.py       # PyTesseract PDF orientation detection
    │
    └── worker/
        └── ocr_worker.py            # ONNX/Doctr single-page OCR worker
```

---

## Architecture: LangGraph Agentic Workflow

```
POST /ocr
   │
   ▼
┌──────────────────────┐
│   Decision Agent     │ ← Rule-based (vision_model / scanned_document flags)
│   (agent_tools.py)   │    Falls back to Azure OpenAI LLM if no flags set
└─────────┬────────────┘
          │
          ▼
┌──────────────────────┐
│   Preprocess Agent   │ ← Pass-through (placeholder for future use)
└─────────┬────────────┘
          │
     ┌────┴────┐
     ▼         ▼
┌─────────┐ ┌──────────┐
│GPT-4o   │ │ONNX/Doctr│
│OCR      │ │OCR       │
└────┬────┘ └────┬─────┘
     │           │
     └─────┬─────┘
           ▼
┌──────────────────────┐
│   Normalize Result   │ ← Uniform output schema
└──────────────────────┘
```

---

## Docker (Alternative)

```bash
docker build -t agentic-ocr .
docker run -p 8000:8000 --env-file .env agentic-ocr
```

> In local mode (`STORAGE_BACKEND=local`), you'll need to mount your local files into the container:
> ```bash
> docker run -p 8000:8000 \
>   -v /path/to/your/files:/data \
>   -e STORAGE_BACKEND=local \
>   agentic-ocr
> ```
> Then use `file_path` like `"/data/document.pdf"` in your requests.

---

## Testing

```bash
# Test server starts
uvicorn main:app --host 0.0.0.0 --port 8000 &

# Health check
curl http://localhost:8000/health

# OCR with file upload
curl -X POST http://localhost:8000/ocr \
  -F "file=@sample.pdf" \
  -F 'request={"input": {"options": {"vision_model": "false"}}}'
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Framework | FastAPI, Uvicorn |
| Agent Orchestration | LangGraph |
| OCR (Local) | python-doctr, ONNX Runtime, PyTesseract |
| OCR (Cloud) | Azure OpenAI GPT-4o Vision |
| File Processing | PyMuPDF, Pillow, python-docx |
| Caching | Local filesystem or Azure Blob Storage (pickle, toggle via `STORAGE_BACKEND`) |

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'torch'`
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### `pytesseract.pytesseract.TesseractNotFoundError`
Set the `TESSERACT_CMD` environment variable in your `.env` file:

```env
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

Or point it to wherever you installed Tesseract (Linux/macOS example):

```env
TESSERACT_CMD=/usr/bin/tesseract
```

### Server starts but OCR returns errors

**If using local mode (`STORAGE_BACKEND=local`):**
- Make sure `file_path` in your request points to an **existing file on disk**.
- Verify the file extension is supported (`.pdf`, `.jpg`, `.jpeg`, `.png`, `.txt`, `.docx`).
- Check that the ONNX/Doctr model downloaded on first run (it fetches model weights once).

**If using Azure mode (`STORAGE_BACKEND=azure`):**
- Check that `.env` has `AZURE_STORAGE_CONNECTION_STRING` set and valid.
- Verify the blob URL in `file_path` is accessible.

### Memory issues with ONNX engine
Lower `NUM_WORKERS` in `.env`:
```env
NUM_WORKERS=2
```
