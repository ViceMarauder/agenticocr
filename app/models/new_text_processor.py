import logging
from concurrent.futures import ProcessPoolExecutor

logging.basicConfig(level=logging.INFO)

class TextProcessor:
    def __init__(self, predictor=None):
        self.predictor = predictor

    def process(self, text_path, output_dir=None):
        logging.info(f"Processing text file: {text_path}")
        with open(text_path, 'r', encoding='utf-8') as f:
            content = f.read()

        lines = content.split('\n')
        cleaned_lines = []

        chunk_size = 500
        with ProcessPoolExecutor() as executor:
            for i in range(0, len(lines), chunk_size):
                chunk = lines[i:i + chunk_size]
                cleaned_lines += list(executor.map(self._strip_line, chunk))
                logging.info(f"Cleaned {min(i + chunk_size, len(lines))}/{len(lines)} lines")

        cleaned = '\n'.join([line for line in cleaned_lines if line])
        return {
            "original": content,
            "cleaned": cleaned,
            "length": len(cleaned.split())
        }

    @staticmethod
    def _strip_line(line):
        return line.strip()
