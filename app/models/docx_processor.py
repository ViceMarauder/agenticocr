import docx
from app.models.image_processor import ImageProcessor
from PIL import Image
import io

class DocxProcessor:
    def __init__(self, predictor):
        self.predictor = predictor
        self.img_processor = ImageProcessor(predictor)

    def process(self, docx_path, output_dir=None):
        doc = docx.Document(docx_path)
        full_text = []
        for para in doc.paragraphs:
            full_text.append(para.text)

        # Optionally process embedded images
        images = []
        rels = doc.part._rels
        for rel in rels:
            rel = rels[rel]
            if "image" in rel.target_ref:
                image_data = rel.target_part.blob
                img = Image.open(io.BytesIO(image_data))
                temp_img = io.BytesIO()
                img.save(temp_img, format="JPEG")
                result = self.img_processor.process(temp_img, output_dir)
                images.append(result)

        return {"text": "\n".join(full_text), "images": images}
