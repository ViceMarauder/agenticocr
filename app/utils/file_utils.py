from pathlib import Path

class FileUtils:
    def get_file_type(self, path):
        ext = Path(path).suffix.lower()
        if ext in ['.pdf']:
            return 'pdf'
        elif ext in ['.jpg', '.jpeg', '.png']:
            return 'image'
        elif ext in ['.txt']:
            return 'text'
        elif ext in ['.docx']:
            return 'docx'
        else:
            return None