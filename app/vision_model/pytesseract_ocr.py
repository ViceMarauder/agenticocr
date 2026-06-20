import pytesseract
import fitz
from PIL import Image
import tempfile
import os
from dotenv import load_dotenv
import logging
import base64
from io import BytesIO
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

load_dotenv()

class PyTesseractOCR:
    def __init__(self, config=None, max_workers=int(os.environ.get('NUM_WORKERS','16'))):
        self.config = config or ""
        self.max_workers = max_workers
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        # Use TESSERACT_CMD env var if set, otherwise fall back to the default install path
        tesseract_path = os.environ.get("TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        if tesseract_path:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
            self.logger.info("Using Tesseract: %s", tesseract_path)

    def _process_page(self, page_num, page):
        try:
            pix = page.get_pixmap(dpi=300)
            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

            osd = pytesseract.image_to_osd(image, output_type=pytesseract.Output.DICT)
            angle = osd.get("rotate", 0)

            if angle != 0:
                image = image.rotate(-angle, expand=True)
                self.logger.info(f"[Thread] Page {page_num} rotated by {angle} degrees.")
            else:
                self.logger.info(f"[Thread] Page {page_num} did not require rotation.")

            buffered = BytesIO()
            image.save(buffered, format="PNG")
            img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
            return page_num, {"status": "success", "image_b64": img_b64}

        except Exception as e:
            self.logger.warning(f"[Thread] Failed to process page {page_num}: {e}")
            return page_num, {"status": "failed", "error": str(e)}

    def correct_orientation_pdf(self, file_path: str, options: dict = None) -> dict:
        options = options or {}
        base64_images = []

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                local_pdf_path = os.path.join(tmpdir, "temp.pdf")

                # Download if it's a URL
                if file_path.startswith("http"):
                    self.logger.info(f"Downloading PDF from URL: {file_path}")
                    response = requests.get(file_path)
                    response.raise_for_status()
                    with open(local_pdf_path, 'wb') as f:
                        f.write(response.content)
                else:
                    self.logger.info(f"Using local PDF path: {file_path}")
                    with open(file_path, 'rb') as src, open(local_pdf_path, 'wb') as dst:
                        dst.write(src.read())

                # Extract pages
                with fitz.open(local_pdf_path) as doc:
                    results = [None] * len(doc)

                    with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                        futures = [
                            executor.submit(self._process_page, page_num, page)
                            for page_num, page in enumerate(doc)
                        ]
                        for future in as_completed(futures):
                            page_num, result = future.result()
                            results[page_num] = result

                for res in results:
                    if res and res["status"] == "success":
                        base64_images.append(res["image_b64"])
                    else:
                        self.logger.warning(f"Page skipped due to processing failure: {res}")

        except Exception as e:
            self.logger.error(f"Orientation correction failed: {e}")
            return {"status": "failed", "error": str(e)}

        self.logger.info(f"Orientation correction complete. Total pages processed: {len(base64_images)}")
        return {
            "status": "success",
            "base64_images": base64_images
        }
