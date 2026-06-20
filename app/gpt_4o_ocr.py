import os
import json
import tempfile
import logging
from pathlib import Path
from dotenv import load_dotenv
from typing import List
from concurrent.futures import ThreadPoolExecutor, as_completed

from azure.storage.blob import BlobServiceClient
from app.vision_model.pytesseract_ocr import PyTesseractOCR
from app.utils.cache import LocalFileCache, AzureBlobCache

load_dotenv()

os.environ["NUM_WORKERS"] = os.environ.get("NUM_WORKERS", "16")

STORAGE_BACKEND = os.environ.get("STORAGE_BACKEND", "local").lower()

# Initialize logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global components
orientation_corrector = None
openai_client = None
ocr_cache = None

def init():
    global orientation_corrector, openai_client, ocr_cache
    logger.info("Initializing GPT-4o Vision engine (backend=%s)...", STORAGE_BACKEND)

    orientation_corrector = PyTesseractOCR()

    # ── Azure OpenAI client (always needed for GPT-4o Vision calls) ──
    api_key = os.environ.get("AZURE_OPENAI_API_KEY")
    api_ver = os.environ.get("OPENAI_API_VERSION", "2024-08-01-preview")
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
    if api_key and endpoint:
        from openai import AzureOpenAI
        openai_client = AzureOpenAI(
            api_key=api_key,
            api_version=api_ver,
            azure_endpoint=endpoint,
            azure_deployment="gpt-4o",
        )
        logger.info("AzureOpenAI client created.")
    else:
        logger.warning("AZURE_OPENAI_API_KEY / AZURE_OPENAI_ENDPOINT not set — GPT-4o Vision calls will fail.")

    # ── Cache backend ──
    if STORAGE_BACKEND == "azure":
        conn_str = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
        if conn_str:
            try:
                ocr_cache = AzureBlobCache(conn_str)
                logger.info("Azure Blob cache initialized.")
            except Exception as e:
                logger.warning("Failed to init Azure cache: %s", e)
        else:
            logger.warning("AZURE_STORAGE_CONNECTION_STRING not set — cache disabled.")
    else:
        try:
            ocr_cache = LocalFileCache()
            logger.info("Local file cache initialized.")
        except Exception as e:
            logger.warning("Failed to init local cache: %s", e)

    logger.info("GPT-4o engine init complete.")


def run(raw_data):
    try:
        body = json.loads(raw_data)
        connection_string = body.get('conn_str') or os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
        data = body["input"]
        file_path = data["file_path"]
        options = data.get("options", {})
        cache_command = data.get("cache_command")

        # ── Cache management commands ──
        if cache_command and ocr_cache:
            if cache_command == "clear_all":
                ocr_cache.clear_cache()
                return {"status": "success", "message": "All cache cleared"}
            elif cache_command == "clear_file":
                ocr_cache.clear_cache(file_path)
                return {"status": "success", "message": f"Cache cleared for {file_path}"}
            elif cache_command == "stats":
                stats = ocr_cache.get_cache_stats()
                return {"status": "success", "cache_stats": stats}

        # ── Local file path — process directly ──
        if os.path.exists(file_path):
            return _process_local_file(file_path, options)

        # ── Azure Blob Storage path ──
        if ocr_cache:
            cached = ocr_cache.get_cached_result(file_path, options)
            if cached:
                logger.info("Returning cached OCR result.")
                return {"status": "success", "cached": True, **cached}

        with tempfile.TemporaryDirectory() as temp_dir:
            downloaded_files = download_blob(file_path, temp_dir, connection_string)
            if not downloaded_files:
                return {"error": "No files downloaded", "status": "failed"}

            results = []
            for local_file_path in downloaded_files:
                try:
                    logger.info("Running orientation detection and correction...")
                    correction_result = orientation_corrector.correct_orientation_pdf(local_file_path, options)
                    if correction_result.get("status") != "success":
                        raise Exception(f"Orientation correction failed: {correction_result.get('error')}")

                    base64_images = correction_result.get("base64_images", [])
                    ocr_results = extract_text_from_base64_images(base64_images)

                    result = {
                        "filename": Path(local_file_path).name,
                        "file_path": local_file_path,
                        "ocr_results": ocr_results,
                        "full_text": "\n\n".join([p['text'] for p in ocr_results if p['status'] == 'success']),
                        "status": "success"
                    }

                    if ocr_cache:
                        ocr_cache.save_result_to_cache(file_path, result, options)
                    results.append(result)

                except Exception as e:
                    results.append({
                        'filename': Path(local_file_path).name,
                        'error': str(e),
                        'status': 'failed'
                    })

            return {
                "status": "success",
                "total_files": len(downloaded_files),
                "processed_files": len([r for r in results if r.get('status') == 'success']),
                "failed_files": len([r for r in results if r.get('status') == 'failed']),
                "result": results
            }

    except Exception as e:
        logger.error(f"Error during run: {e}")
        return {"status": "error", "error": str(e), "message": "An error occurred during processing"}


def _process_local_file(file_path: str, options: dict) -> dict:
    """Process a local file with GPT-4o Vision — skip Azure Blob download."""
    global orientation_corrector, openai_client, ocr_cache

    if not openai_client:
        return {"status": "error", "error": "AzureOpenAI client not initialized — check AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT"}

    # 1. Check cache
    if ocr_cache:
        cached = ocr_cache.get_cached_result(file_path, options)
        if cached:
            logger.info("Returning cached result for %s", file_path)
            return {"status": "success", "cached": True, **cached}

    # 2. Orientation correction
    logger.info("Running orientation detection and correction on %s", file_path)
    correction_result = orientation_corrector.correct_orientation_pdf(file_path, options)
    if correction_result.get("status") != "success":
        return {"status": "error", "error": f"Orientation correction failed: {correction_result.get('error')}"}

    base64_images = correction_result.get("base64_images", [])

    # 3. GPT-4o Vision OCR
    ocr_results = extract_text_from_base64_images(base64_images)

    result = {
        "filename": Path(file_path).name,
        "file_path": file_path,
        "ocr_results": ocr_results,
        "full_text": "\n\n".join([p['text'] for p in ocr_results if p['status'] == 'success']),
        "status": "success",
    }

    # 4. Cache result
    if ocr_cache:
        ocr_cache.save_result_to_cache(file_path, result, options)

    return {
        "status": "success",
        "total_files": 1,
        "processed_files": 1,
        "failed_files": 0,
        "result": [result],
    }

def extract_text_from_base64_images(base64_images: List[str]) -> List[dict]:
    results = [None] * len(base64_images)

    def process_image(idx, img_b64):
        try:
            logger.info(f"[Thread-{idx}] Starting OCR for page {idx + 1}")
            response = openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Please extract all visible text from this image (OCR):"},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{img_b64}",
                                    "detail": "high"
                                }
                            }
                        ],
                    }
                ],
                max_tokens=2048,
                temperature=0.0,
            )
            extracted_text = response.choices[0].message.content.strip()
            logger.info(f"[Thread-{idx}] OCR successful")
            return idx, {
                "page": idx + 1,
                "text": extracted_text,
                "status": "success"
            }
        except Exception as e:
            logger.error(f"[Thread-{idx}] OCR failed: {e}")
            return idx, {
                "page": idx + 1,
                "text": "",
                "status": "failed",
                "error": str(e)
            }

    with ThreadPoolExecutor(max_workers=int(os.environ['NUM_WORKERS'])) as executor:
        futures = [executor.submit(process_image, i, img) for i, img in enumerate(base64_images)]
        for future in as_completed(futures):
            idx, result = future.result()
            results[idx] = result

    return results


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
