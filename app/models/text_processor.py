class TextProcessor:
    def __init__(self, predictor=None):
        self.predictor = predictor

    def process(self, text_path, output_dir=None):
        with open(text_path, 'r', encoding='utf-8') as f:
            content = f.read()
        cleaned = self._clean_text(content)
        return {
            "original": content,
            "cleaned": cleaned,
            "length": len(cleaned.split())
        }

    def _clean_text(self, text):
        lines = [line.strip() for line in text.split('\n')]
        return '\n'.join([line for line in lines if line])
