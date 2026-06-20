import os
import json
import tempfile
from pathlib import Path
from dotenv import load_dotenv
from typing import Any

from azure.storage.blob import BlobServiceClient
from onnxtr.models import ocr_predictor, EngineConfig
from onnxruntime import SessionOptions
from app.utils.settings import DOCTR_CONFIG
from app.models.new_pdf_processor import PDFProcessor
from app.models.new_docx_processor import DocxProcessor
from app.models.new_text_processor import TextProcessor
from app.models.new_image_processor import ImageProcessor
from app.utils.file_handler import FileHandler
from app.utils.file_utils import FileUtils
from app.vision_model.pytesseract_ocr import PyTesseractOCR
from app.utils.cache import LocalFileCache, AzureBlobCache

load_dotenv()

os.environ["ONNXTR_MULTIPROCESSING_DISABLE"] = "TRUE"
os.environ["ONEDNN_PRIMITIVE_CACHE_CAPACITY"] = "1"

STORAGE_BACKEND = os.environ.get("STORAGE_BACKEND", "local").lower()

ocr_engine = None
file_handler = None
file_utils = None
ocr_cache = None
orientation_corrector = None

class OCREngine:
    def __init__(self):
        self.predictor = None
        self._initialize_predictor()
        self._initialize_processors()

    def _initialize_predictor(self):
        general_options = SessionOptions()
        general_options.enable_cpu_mem_arena = False
        general_options.intra_op_num_threads = int(os.environ.get('NUM_WORKERS', '16'))  # Adjust to CPU cores
        engine_config = EngineConfig(session_options=general_options, providers=["CPUExecutionProvider"])  
        self.predictor = ocr_predictor(**DOCTR_CONFIG, det_engine_cfg=engine_config, reco_engine_cfg=engine_config, clf_engine_cfg=engine_config)
        self.orientation_corrector = PyTesseractOCR()

    def _initialize_processors(self):
        self.processors = {
            'pdf': PDFProcessor(predictor=self.predictor, orientation_corrector=self.orientation_corrector),
            'docx': DocxProcessor(self.predictor),
            'text': TextProcessor(self.predictor),
            'image': ImageProcessor(self.predictor)
        }

    def process_file(self, file_path, file_type, output_dir=None, options = None):
        if file_type not in self.processors:
            raise ValueError(f"Unsupported file type: {file_type}")
        return self.processors[file_type].process(file_path, output_dir) if file_type != 'pdf' else self.processors[file_type].process(file_path,output_dir,options)

def init():
    global ocr_engine, file_handler, file_utils, ocr_cache, orientation_corrector
    print("Initializing OCR Engine (backend=%s)..." % STORAGE_BACKEND)
    ocr_engine = OCREngine()
    file_handler = FileHandler()
    file_utils = FileUtils()
    orientation_corrector = PyTesseractOCR()
    init_cache()
    print("OCR Engine initialized successfully!")

def init_cache():
    global ocr_cache
    if STORAGE_BACKEND == "azure":
        conn_str = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
        if not conn_str:
            print("AZURE_STORAGE_CONNECTION_STRING not set — cache disabled")
            return
        try:
            ocr_cache = AzureBlobCache(conn_str)
            print("Azure Blob cache initialized.")
        except Exception as e:
            print(f"Failed to initialize Azure cache: {e}")
    else:
        try:
            ocr_cache = LocalFileCache()
            print("Local file cache initialized.")
        except Exception as e:
            print(f"Failed to initialize local cache: {e}")

def run(raw_data, options: dict | Any = None):
    global ocr_engine, ocr_cache
    try:
        body = json.loads(raw_data)
        connection_string = body.get('conn_str') or os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
        data = body["input"]
        file_path = data["file_path"]
        options = data.get("options", {})

        # ------------------------------------------------------------------
        # Cache management commands (work with any backend)
        # ------------------------------------------------------------------
        cache_command = data.get("cache_command")
        if cache_command and ocr_cache:
            if cache_command == "clear_all":
                ocr_cache.clear_cache()
                return {"status": "success", "message": "All cache cleared"}
            elif cache_command == "clear_file":
                if os.path.exists(file_path):
                    ocr_cache.clear_cache(file_path)
                    return {"status": "success", "message": f"Cache cleared for {file_path}"}
                ocr_cache.clear_cache(file_path)
                return {"status": "success", "message": f"Cache cleared for {file_path}"}
            elif cache_command == "stats":
                stats = ocr_cache.get_cache_stats()
                return {"status": "success", "cache_stats": stats}

        # ------------------------------------------------------------------
        # Local file path — process directly without Azure
        # ------------------------------------------------------------------
        if os.path.exists(file_path):
            return _process_local_file(file_path, options)

        # ------------------------------------------------------------------
        # Azure Blob Storage path (legacy / STORAGE_BACKEND=azure)
        # ------------------------------------------------------------------
        with tempfile.TemporaryDirectory() as temp_dir:
            downloaded_files = download_blob(file_path, temp_dir, connection_string)
            if not downloaded_files:
                return {"error": "No files downloaded", "status": "failed"}

            results = []
            for local_file_path in downloaded_files:
                try:
                    result = process_file_with_ocr(local_file_path, file_path, options)
                    if result:
                        result['filename'] = Path(local_file_path).name
                        result['file_path'] = local_file_path
                        result['cached'] = ocr_cache.get_cached_result(file_path, options) is not None if ocr_cache else False
                        results.append(result)
                except Exception as e:
                    results.append({
                        'filename': Path(local_file_path).name,
                        'error': str(e),
                        'status': 'failed'
                    })

            total_text_length = sum(len(r.get('text', '')) for r in results if 'text' in r)
            cached_results = sum(1 for r in results if r.get('cached', False))
            return {
                "status": "success",
                "cache_enabled": True,
                "total_files": len(downloaded_files),
                "processed_files": len([r for r in results if 'error' not in r]),
                "failed_files": len([r for r in results if 'error' in r]),
                "results": results,
                "summary": {
                    "total_text_extracted": total_text_length,
                    "average_text_per_file": total_text_length / len(results) if results else 0,
                    "cached_results_used": cached_results,
                    "cache_hit_rate": (cached_results / len(results)) * 100 if results else 0
                }
            }
    except Exception as e:
        return {"status": "error", "error": str(e), "message": "An error occurred during processing"}


def _process_local_file(file_path: str, options: dict) -> dict:
    """Process a file that already exists on the local filesystem."""
    global ocr_engine, ocr_cache

    # 1. Check local cache
    if ocr_cache:
        cached = ocr_cache.get_cached_result(file_path, options)
        if cached:
            return {
                "status": "success",
                "cache_enabled": True,
                "results": [{**cached["result"], "cached": True}],
            }

    # 2. Determine file type and process
    file_type = file_utils.get_file_type(file_path)
    if not file_type:
        return {"status": "error", "error": f"Unsupported file type: {Path(file_path).suffix}"}

    try:
        result = ocr_engine.process_file(file_path, file_type, options=options)
    except Exception as e:
        return {"status": "error", "error": str(e)}

    if not result:
        return {"status": "error", "error": "OCR processing returned no result"}

    # 3. Wrap result in the same envelope the blob path returns
    wrapped = {
        "filename": Path(file_path).name,
        "file_path": file_path,
        **result,
    }

    # 4. Save to cache
    if ocr_cache:
        ocr_cache.save_result_to_cache(file_path, wrapped, options)

    return {
        "status": "success",
        "cache_enabled": bool(ocr_cache),
        "total_files": 1,
        "processed_files": 1 if wrapped.get("status") != "failed" else 0,
        "failed_files": 0 if wrapped.get("status") != "failed" else 1,
        "results": [{**wrapped, "cached": False}],
        "summary": {
            "total_text_extracted": len(wrapped.get("text", "")),
            "average_text_per_file": len(wrapped.get("text", "")),
            "cached_results_used": 0,
            "cache_hit_rate": 0.0,
        },
    }

def download_blob(file_path, temp_dir, connection_string):
    try:
        file_name = file_path.split("/")[-1]
        local_file_path = f"{temp_dir}/{file_name}"
        container_name = file_path.split("/")[3]
        blob_name = file_path.split(container_name + "/")[-1]

        blob_service_client = BlobServiceClient.from_connection_string(connection_string)
        container_client = blob_service_client.get_container_client(container_name)
        blob_client = container_client.get_blob_client(blob_name)

        with open(local_file_path, "wb") as download_file:
            download_file.write(blob_client.download_blob().readall())
        return [local_file_path]
    except Exception as e:
        raise Exception(f"Failed to download blob from {file_path}: {str(e)}")

def process_file_with_ocr(file_path, original_blob_path, options=None):
    global orientation_corrector
    if not ocr_engine:
        raise Exception("OCR Engine not initialized")

    if options is None:
        options = {}

    # Step 1: Use file_utils to determine type
    file_type = file_utils.get_file_type(file_path)
    if not file_type:
        raise Exception(f"Unsupported file type: {Path(file_path).suffix}")

    # Step 2: Check cache (if enabled and not orientation correction path)
    if ocr_cache:
        cached_result = ocr_cache.get_cached_result(original_blob_path, options)
        if cached_result:
            return {
                **cached_result['result'],
                "cached": True
            }

    # Step 3: Run the main OCR pipeline (Doctr or GPT-4o Vision)
    result = ocr_engine.process_file(file_path, file_type, options=options)

    if ocr_cache:
        ocr_cache.save_result_to_cache(original_blob_path, result, options)

    return result
