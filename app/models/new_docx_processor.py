import docx
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from app.models.image_processor import ImageProcessor
from PIL import Image
import io
import base64

logging.basicConfig(level=logging.INFO)

class DocxProcessor:
    def __init__(self, predictor):
        self.predictor = predictor
        self.img_processor = ImageProcessor(predictor)

    def process(self, docx_path, output_dir=None):
        logging.info(f"Processing DOCX: {docx_path}")
        doc = docx.Document(docx_path)
        full_text = [para.text for para in doc.paragraphs]

        image_blobs = []
        for rel in doc.part._rels.values():
            if "image" in rel.target_ref:
                image_data = rel.target_part.blob
                encoded = base64.b64encode(image_data).decode("utf-8")
                image_blobs.append(encoded)

        images = []
        with ProcessPoolExecutor() as executor:
            futures = [executor.submit(self._process_image_base64, b64, output_dir) for b64 in image_blobs]

            for idx, future in enumerate(as_completed(futures), 1):
                try:
                    images.append(future.result())
                    logging.info(f"Processed image {idx}/{len(image_blobs)}")
                except Exception as e:
                    logging.error(f"Image {idx} failed: {e}")

        return {"text": "\n".join(full_text), "images": images}

    def _process_image_base64(self, encoded_data, output_dir):
        image_data = base64.b64decode(encoded_data)
        img = Image.open(io.BytesIO(image_data))
        temp_img = io.BytesIO()
        img.save(temp_img, format="JPEG")
        return self.img_processor.process(temp_img, output_dir)
