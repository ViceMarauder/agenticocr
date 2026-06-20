import fitz
import io
import os
from dotenv import load_dotenv
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from app.worker.ocr_worker import render_and_ocr
import base64


load_dotenv()

class PDFProcessor:
    def __init__(self, predictor=None, orientation_corrector=None):
        self.predictor = predictor  # Not used directly
        self.orientation_corrector = orientation_corrector  # PyTesseractOCR instance
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    def process(self, pdf_path, output_dir=None, options=None):
        self.logger.info(f"Processing PDF: {pdf_path}")
        if options is None:
            options = {}

        detect_orientation = options.get("detect_orientation", "False") == "True"
        base64_images = []

        # Step 1: Orientation correction if enabled
        if detect_orientation and self.orientation_corrector:
            self.logger.info("Running orientation correction")
            correction_result = self.orientation_corrector.correct_orientation_pdf(pdf_path, options)
            if correction_result.get("status") != "success":
                self.logger.error(f"Orientation correction failed: {correction_result.get('error')}")
                return {
                    "filename": pdf_path,
                    "error": f"Orientation correction failed: {correction_result.get('error')}",
                    "status": "failed"
                }
            base64_images = correction_result.get('base64_images', [])
            if not base64_images:
                self.logger.warning("No base64 images returned from orientation correction")
        else:
            self.logger.info("Skipping orientation correction")

        # Step 2: Render PDF pages to bytes
        image_bytes_list = []
        try:
            doc = fitz.open(pdf_path)
            num_pages = doc.page_count
            self.logger.info(f"PDF has {num_pages} pages")

            if base64_images:
                # Use orientation-corrected images
                for idx, b64_img in enumerate(base64_images):
                    try:
                        img_data = base64.b64decode(b64_img)
                        img = Image.open(io.BytesIO(img_data)).convert('L')  # Grayscale
                        img = img.resize((600, 800))  # Resize for speed
                        buffer = io.BytesIO()
                        img.save(buffer, format="PNG")  # PNG for OCR quality
                        image_bytes_list.append(buffer.getvalue())
                        self.logger.info(f"Processed orientation-corrected page {idx}")
                    except Exception as e:
                        self.logger.error(f"Failed to process base64 image {idx}: {str(e)}")
                        continue
            else:
                # Render pages directly
                for page_num in range(num_pages):
                    try:
                        page = doc[page_num]
                        pix = page.get_pixmap(dpi=200)  # Lower DPI for speed
                        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert('L')
                        img = img.resize((600, 800))
                        buffer = io.BytesIO()
                        img.save(buffer, format="PNG")
                        image_bytes_list.append(buffer.getvalue())
                        self.logger.info(f"Rendered page {page_num}")
                    except Exception as e:
                        self.logger.error(f"Failed to render page {page_num}: {str(e)}")
                        continue
            doc.close()
        except Exception as e:
            self.logger.error(f"Failed to open PDF {pdf_path}: {str(e)}")
            return {
                "filename": pdf_path,
                "error": str(e),
                "status": "failed"
            }

        if not image_bytes_list:
            self.logger.error("No pages processed successfully")
            return {
                "filename": pdf_path,
                "error": "No pages processed successfully",
                "status": "failed"
            }

        # Step 3: Process images in parallel with ThreadPoolExecutor
        results = []
        with ThreadPoolExecutor(max_workers=int(os.environ.get('NUM_WORKERS', '16'))) as executor:  # Adjust to CPU cores
            futures = [
                executor.submit(render_and_ocr, image_bytes, idx)
                for idx, image_bytes in enumerate(image_bytes_list)
            ]
            for future in as_completed(futures):
                try:
                    result = future.result()
                    results.append(result)
                    self.logger.info(f"OCR complete for page {result.get('page', 'unknown')}")
                except Exception as e:
                    self.logger.error(f"OCR failed for page: {str(e)}")
                    results.append({
                        "page": len(results),
                        "error": str(e),
                        "status": "failed"
                    })

        # Step 4: Sort results by page index to maintain order
        results.sort(key=lambda x: x.get('page', float('inf')))

        # Step 5: Aggregate results
        aggregated_result = {
            "text": "\n\n".join([r.get("text", "") for r in results if r.get("status") != "failed"]),
            "status": "success" if any(r.get("status") != "failed" for r in results) else "failed",
            "pages": results,
            "num_pages": num_pages,
            "filename": pdf_path
        }
        return aggregated_result