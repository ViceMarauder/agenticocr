import io
import os
from dotenv import load_dotenv
from onnxtr.io import DocumentFile
from onnxtr.models import ocr_predictor, EngineConfig
from onnxruntime import SessionOptions
from PIL import Image
from app.utils.settings import DOCTR_CONFIG
import logging

load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_predictor = None

def init_predictor():
    global _predictor
    if _predictor is None:
        # Optimize ONNX Runtime for CPU
        general_options = SessionOptions()
        general_options.enable_cpu_mem_arena = False
        general_options.intra_op_num_threads = int(os.environ.get('NUM_WORKERS', '16'))  # Adjust to CPU cores
        engine_config = EngineConfig(session_options=general_options, providers=["CPUExecutionProvider"])
        _predictor = ocr_predictor(
            **DOCTR_CONFIG,
            det_engine_cfg=engine_config,
            reco_engine_cfg=engine_config,
            clf_engine_cfg=engine_config
        )
        logger.info("OCR predictor initialized with optimized ONNX Runtime settings")

def render_and_ocr(image_bytes: bytes, page_idx: int) -> dict:
    """
    Process a single page's image bytes with OnnxTR OCR.
    
    Args:
        image_bytes (bytes): Image data in PNG format.
        page_idx (int): Page index for logging and output.
    
    Returns:
        dict: OCR result with text, status, and page index.
    """
    init_predictor()
    try:
        # Load and preprocess image
        img = Image.open(io.BytesIO(image_bytes)).convert('L')  # Grayscale
        img = img.resize((600, 800))  # Resize for speed
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")  # PNG for OCR quality
        doctr_doc = DocumentFile.from_images(buffer.getvalue())

        # Run OCR
        import time
        start = time.time()
        result = _predictor(doctr_doc)
        text = result.pages[0].render()
        logger.info(f"OCR inference time for page {page_idx}: {time.time() - start} seconds")

        return {
            "text": text,
            "status": "success",
            "page": page_idx
        }
    except Exception as e:
        logger.error(f"OCR failed for page {page_idx}: {str(e)}")
        return {
            "page": page_idx,
            "error": str(e),
            "status": "failed"
        }