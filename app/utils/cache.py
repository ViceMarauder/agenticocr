"""OCR result cache backends — local filesystem and Azure Blob Storage."""
import json
import hashlib
import pickle
import threading
import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


class LocalFileCache:
    """Filesystem-based OCR result cache.

    Stores pickled results under a configurable directory (default: cache/ocr_cache/).
    Same interface as AzureBlobCache so engines can swap between them transparently.
    """

    def __init__(self, cache_dir: Optional[str] = None):
        root = Path(__file__).resolve().parent.parent.parent
        self.cache_dir = Path(cache_dir or (root / "cache" / "ocr_cache"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.memory_cache: dict[str, Any] = {}
        self.cache_size_limit = 50
        self.lock = threading.Lock()
        logger.info("LocalFileCache ready at %s", self.cache_dir)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_file_hash(self, file_path: str, options: dict | None = None) -> str:
        """MD5 of path + mtime/size (if local) + serialised options."""
        p = Path(file_path)
        if p.exists():
            stat = p.stat()
            parts = [file_path, str(stat.st_mtime), str(stat.st_size)]
        else:
            parts = [file_path]
        parts.append(json.dumps(options or {}, sort_keys=True))
        return hashlib.md5("_".join(parts).encode()).hexdigest()

    # ------------------------------------------------------------------
    # Public API  (mirrors AzureBlobCache)
    # ------------------------------------------------------------------

    def get_cached_result(self, file_path: str, options: dict | None = None) -> Any | None:
        try:
            h = self._get_file_hash(file_path, options)
            with self.lock:
                if h in self.memory_cache:
                    return {"result": self.memory_cache[h]}

            cache_file = self.cache_dir / f"{h}.pkl"
            if not cache_file.exists():
                logger.info("Cache miss for %s", Path(file_path).name)
                return None

            with open(cache_file, "rb") as f:
                data = pickle.load(f)

            with self.lock:
                if len(self.memory_cache) >= self.cache_size_limit:
                    self.memory_cache.popitem(last=False)
                self.memory_cache[h] = data["result"]

            logger.info("Cache hit for %s", Path(file_path).name)
            return data
        except Exception as exc:
            logger.warning("Failed to read cache for %s: %s", Path(file_path).name, exc)
            return None

    def save_result_to_cache(self, file_path: str, result: Any, options: dict | None = None) -> None:
        try:
            h = self._get_file_hash(file_path, options)
            with self.lock:
                if len(self.memory_cache) >= self.cache_size_limit:
                    self.memory_cache.popitem(last=False)
                self.memory_cache[h] = result

            cache_file = self.cache_dir / f"{h}.pkl"
            with open(cache_file, "wb") as f:
                pickle.dump(
                    {"result": result, "file_path": file_path, "options": options},
                    f,
                )
        except Exception as exc:
            logger.error("Failed to save cache for %s: %s", Path(file_path).name, exc)

    def clear_cache(self, file_path: str | None = None) -> None:
        try:
            if file_path:
                h = self._get_file_hash(file_path)
                (self.cache_dir / f"{h}.pkl").unlink(missing_ok=True)
            else:
                for p in self.cache_dir.glob("*.pkl"):
                    p.unlink()
            logger.info("Cache cleared")
        except Exception as exc:
            logger.warning("Failed to clear cache: %s", exc)

    def get_cache_stats(self) -> dict:
        try:
            files = list(self.cache_dir.glob("*.pkl"))
            return {
                "total_files": len(files),
                "cache_directory": str(self.cache_dir),
                "memory_cache_keys": len(self.memory_cache),
            }
        except Exception as exc:
            logger.warning("Failed to get cache stats: %s", exc)
            return {}


class AzureBlobCache:
    """Azure Blob Storage-backed OCR result cache.

    Requires ``azure-storage-blob`` to be installed and
    ``AZURE_STORAGE_CONNECTION_STRING`` to be set.
    """

    def __init__(self, connection_string: str, container_name: str = "intellidoc-new"):
        from azure.storage.blob import BlobServiceClient
        from azure.core.exceptions import ResourceNotFoundError  # noqa: F401

        self.logger = logging.getLogger(__name__)
        self.client = BlobServiceClient.from_connection_string(connection_string)
        self.container_name = container_name
        self.cache_folder = "ocr-processed-cache"
        self.memory_cache: dict[str, Any] = {}
        self.cache_size_limit = 50
        self.lock = threading.Lock()
        self._ResourceNotFoundError = ResourceNotFoundError

        try:
            self.client.create_container(container_name)
            self.logger.info("Created cache container: %s", container_name)
        except Exception:
            self.logger.info("Using existing cache container: %s", container_name)

        self._ensure_cache_folder_exists()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_cache_folder_exists(self) -> None:
        try:
            cc = self.client.get_container_client(self.container_name)
            blobs = list(cc.list_blobs(name_starts_with=f"{self.cache_folder}/"))
            if not blobs:
                bc = self.client.get_blob_client(
                    container=self.container_name,
                    blob=f"{self.cache_folder}/.folder_placeholder",
                )
                bc.upload_blob(b"placeholder", overwrite=True)
        except Exception as exc:
            self.logger.warning("Failed to ensure cache folder: %s", exc)

    def _get_file_hash(self, file_path: str, options: dict | None = None) -> str:
        info = f"{file_path}_{json.dumps(options or {}, sort_keys=True)}"
        return hashlib.md5(info.encode()).hexdigest()

    def _blob_name(self, file_hash: str) -> str:
        return f"{self.cache_folder}/{file_hash}.pkl"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_cached_result(self, file_path: str, options: dict | None = None) -> Any | None:
        try:
            h = self._get_file_hash(file_path, options)
            with self.lock:
                if h in self.memory_cache:
                    return {"result": self.memory_cache[h]}

            bc = self.client.get_blob_client(
                container=self.container_name, blob=self._blob_name(h)
            )
            data = pickle.loads(bc.download_blob().readall())

            with self.lock:
                if len(self.memory_cache) >= self.cache_size_limit:
                    self.memory_cache.popitem(last=False)
                self.memory_cache[h] = data["result"]

            self.logger.info("Cache hit for %s", Path(file_path).name)
            return data
        except self._ResourceNotFoundError:
            self.logger.info("Cache miss for %s", Path(file_path).name)
            return None
        except Exception as exc:
            self.logger.warning("Failed to load cache for %s: %s", file_path, exc)
            return None

    def save_result_to_cache(self, file_path: str, result: Any, options: dict | None = None) -> None:
        try:
            self._ensure_cache_folder_exists()
            h = self._get_file_hash(file_path, options)
            with self.lock:
                if len(self.memory_cache) >= self.cache_size_limit:
                    self.memory_cache.popitem(last=False)
                self.memory_cache[h] = result

            threading.Thread(
                target=self._save,
                args=(h, result, file_path, options),
                daemon=True,
            ).start()
        except Exception as exc:
            self.logger.error("Failed to cache result for %s: %s", Path(file_path).name, exc)

    def _save(self, file_hash: str, result: Any, file_path: str, options: dict) -> None:
        try:
            blob_name = self._blob_name(file_hash)
            data = pickle.dumps(
                {"result": result, "file_path": file_path, "options": options}
            )
            self.client.get_blob_client(
                container=self.container_name, blob=blob_name
            ).upload_blob(data, overwrite=True)
        except Exception as exc:
            logger.error("Background cache save failed: %s", exc)

    def clear_cache(self, file_path: str | None = None) -> None:
        try:
            cc = self.client.get_container_client(self.container_name)
            if file_path:
                h = self._get_file_hash(file_path)
                cc.delete_blob(self._blob_name(h))
            else:
                for b in cc.list_blobs(name_starts_with=f"{self.cache_folder}/"):
                    cc.delete_blob(b.name)
        except Exception as exc:
            logger.warning("Failed to clear cache: %s", exc)

    def get_cache_stats(self) -> dict:
        try:
            cc = self.client.get_container_client(self.container_name)
            blobs = list(cc.list_blobs(name_starts_with=f"{self.cache_folder}/"))
            return {"total_blobs": len(blobs), "memory_cache_keys": len(self.memory_cache)}
        except Exception as exc:
            logger.warning("Failed to get cache stats: %s", exc)
            return {}