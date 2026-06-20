import os
from typing import Dict, Any
from agent_state import OCRState
from app import gpt_4o_ocr, ocr_engine
from openai import AzureOpenAI
from dotenv import load_dotenv

load_dotenv()

# The codebase already exposes gpt_4o_ocr.run(...) and ocr_engine.run(...).
# We will standardize their outputs into a consistent schema with normalize_result().

def normalize_result(engine: str, raw: Dict[str, Any]) -> Dict[str, Any]:
    """Unify output shape across GPT and ONNX OCR runs.
    Ensures keys: filename, file_path, ocr_results(list), full_text(str), status(str), cached(bool?).
    Any extra keys are preserved under 'meta'.
    """
    if raw is None:
        return {"status": "error", "full_text": "", "ocr_results": [], "meta": {"reason": "empty result"}}
    # default fields
    if engine == "gpt":
        result = raw.get("result", {})
        if type(result) is list:
            result = result[0] if result else {}
            filename = result.get("filename", "output.txt")
            text = result.get("full_text", "")
            file_path = result.get("file_path", "")
            status = result.get("status", "False")
            cached = result.get("cached", "False")
            meta = {k: v for k, v in raw.items() if k not in {"filename","file_path","ocr_results","full_text","status","cached"}}
            return {
                "filename": filename,
                "file_path": file_path,
                "full_text": text,
                "status": status,
                "cached": cached,
                "meta": meta
            }
        else:
            filename = result.get("filename", "output.txt")
            text = result.get("full_text", "")
            file_path = result.get("file_path", "")
            status = result.get("status", "False")
            cached = result.get("cached", "False")
            meta = {k: v for k, v in raw.items() if k not in {"filename","file_path","ocr_results", "full_text","status","cached"}}
            return {
                "filename": filename,
                "file_path": file_path,
                "full_text": text,
                "status": status,
                "cached": cached,
                "meta": meta
            }
    if engine == "onnx":
        results = raw.get("results", [{}])
        result = results[0] if results else {}
        filename = result.get("filename", "output.txt")
        text = result.get("text", "")
        file_path = result.get("file_path", "")
        status = result.get("status", "False")
        cached = result.get("cached", "False")
        meta = {k: v for k, v in raw.items() if k not in {"filename","file_path","ocr_results","full_text","status","cached"}}
        return {
            "filename": filename,
            "file_path": file_path,
            "full_text": text,
            "status": status,
            "cached": cached,
            "meta": meta
        }


# ----------------------------
# DECISION AGENT (LLM)
# ----------------------------
def decision_agent(state: OCRState) -> OCRState:
    """Use an LLM to decide which OCR engine to route to.
    Rules (mirrors your original logic):
      - If options.vision_model == true OR options.scanned_document == true -> use GPT ("gpt")
      - Otherwise -> use ONNX engine ("onnx")
    The LLM is used so future prompts/flags can be interpreted flexibly.
    """
    data = state.get("parsed", {})
    options = (data.get("input", {}) or {}).get("options", {})

    # Hard fallback (no LLM needed) if options are explicit.
    vm_flag = str(options.get("vision_model", "False")).lower() == "true"
    scan_flag = str(options.get("scanned_document", "False")).lower() == "true"
    if vm_flag or scan_flag:
        state["engine"] = "gpt"
        return state

    # Otherwise try a small LLM for routing if Azure OpenAI credentials are configured
    api_key = os.environ.get("AZURE_OPENAI_API_KEY")
    api_ver = os.environ.get("OPENAI_API_VERSION")
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
    if api_key and api_ver and endpoint:
        client = AzureOpenAI(
            api_key=api_key,
            api_version=api_ver,
            azure_endpoint=endpoint,
            azure_deployment="gpt-4o"
        )
        system = "You are a strict routing agent. Reply with only 'gpt' or 'onnx'."
        user = f"""JSON input: {state['raw_data']}
Decide OCR engine using these rules:
- If the content appears like photos, screenshots, complex tables, handwriting or user hints at 'vision', use gpt.
- If it's clean digital text or simple PDFs/images without heavy layout, use onnx.
Answer with just: gpt or onnx."""
        try:
            resp = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0
            )
            choice = (resp.choices[0].message.content or "onnx").strip().lower()
            state["engine"] = "gpt" if "gpt" in choice else "onnx"
            return state
        except Exception:
            pass

    # Safe default
    state["engine"] = "onnx"
    return state

# ----------------------------
# PREPROCESSING AGENT (delegates to existing code paths if needed)
# ----------------------------
def preprocessing_agent(state: OCRState) -> OCRState:
    """Placeholder — exists for future enhancements if preprocessing is needed."""
    return state

# ----------------------------
# OCR AGENTS
# ----------------------------
def gpt_ocr_agent(state: OCRState) -> OCRState:
    # Delegates to existing app.gpt_4o_ocr.run which expects raw JSON string
    raw = gpt_4o_ocr.run(state["raw_data"])  # returns dict
    state["result"] = normalize_result(state["engine"],raw)
    return state

def onnx_ocr_agent(state: OCRState) -> OCRState:
    # Delegates to existing app.ocr_engine.run which expects raw JSON string
    raw = ocr_engine.run(state["raw_data"])   # returns dict
    state["result"] = normalize_result(state["engine"],raw)
    return state
