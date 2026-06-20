import io
from onnxtr.io import DocumentFile
from PIL import Image
import fitz  # PyMuPDF

class PDFProcessor:
    def __init__(self, predictor):
        self.predictor = predictor

    def process(self, pdf_path, output_dir=None):
        doc = fitz.open(pdf_path)
        pages = []
        for i in range(len(doc)):
            page = doc[i]
            pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
            img_bytes = pix.tobytes()
            pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            buffer = io.BytesIO()
            pil_img.save(buffer, format="JPEG")
            pages.append(buffer.getvalue())
        doctr_doc = DocumentFile.from_images(pages)
        result = self.predictor(doctr_doc)
        text = "\n\n".join([page.render() for page in result.pages])
        return {"text": text, "pages": len(result.pages)}
