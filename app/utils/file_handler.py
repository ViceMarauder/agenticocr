class FileHandler:
    def save_file(self, file, save_path):
        with open(save_path, 'wb') as f:
            f.write(file.read())