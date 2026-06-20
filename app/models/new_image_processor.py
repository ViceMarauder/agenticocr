import logging
from PIL import Image
import io
from onnxtr.io import DocumentFile

logging.basicConfig(level=logging.INFO)

class ImageProcessor:
    def __init__(self, predictor):
        self.predictor = predictor

    def process(self, image_path, output_dir=None):
        logging.info("Processing image")
        image = Image.open(image_path).convert("RGB")
        enhanced_image = self._enhance(image)
        buffer = io.BytesIO()
        enhanced_image.save(buffer, format="JPEG")
        doc = DocumentFile.from_images(buffer.getvalue())
        result = self.predictor(doc)
        return {"text": result.pages[0].render()}

    def _enhance(self, image):
        if image.width < 1200 or image.height < 1600:
            scale_factor = max(1200 / image.width, 1600 / image.height)
            new_size = (int(image.width * scale_factor), int(image.height * scale_factor))
            image = image.resize(new_size, Image.Resampling.LANCZOS)
        return image
