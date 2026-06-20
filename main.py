from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import JSONResponse
from typing import Dict, Any
from contextlib import asynccontextmanager
import json

from app import gpt_4o_ocr, ocr_engine
from ocr_workflow import ocr_app

@asynccontextmanager
async def lifespan(app: FastAPI):
    # keep original lazy inits
    try:
        gpt_4o_ocr.init()
    except Exception:
        pass
    try:
        ocr_engine.init()
    except Exception:
        pass
    yield

app = FastAPI(lifespan=lifespan)

@app.post("/ocr")
async def run_ocr(file: UploadFile = File(None), request: Request = None):
    """Agentic OCR endpoint using LangGraph.
    Accepts the same JSON body as before; file upload is optional because your
    existing modules can handle blob paths/URLs as specified in the JSON.
    """
    body: Dict[str, Any] = {}
    if request is not None:
        try:
            body = await request.json()
        except Exception:
            body = {}

    if file is not None:
        content = await file.read()
        # Put bytes as base64 for engines that accept it; let existing code read from 'input.file_bytes'
        import base64
        body.setdefault("input", {})
        body["input"]["file_bytes"] = base64.b64encode(content).decode("utf-8")

    # Always ensure options are present in the body
    body.setdefault("input", {})
    body["input"].setdefault("options", {})
    
    #set detect_orientation, or merge in user-provided options
    options = body["input"]["options"]
    options["detect_orientation"] = str(options.get("detect_orientation", "True"))

    raw_data = json.dumps(body)

    result = ocr_app.invoke({
        "raw_data": raw_data,
        "parsed": body,
        "file_path": body.get("input", {}).get("file_path", "")  # optional
    })

    # Return uniform result
    out = result.get("result") or {}
    out["engine"] = result.get("engine")
    return JSONResponse(content=out)

@app.get("/health")
def health():
    return JSONResponse(content={"status": "healthy"})

@app.get("/ready")
def ready():
    return JSONResponse(content={"status": "ready"})
