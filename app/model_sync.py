import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError

LOGGER = logging.getLogger(__name__)


class S3ModelSync:
    def __init__(
        self,
        enabled: bool,
        bucket: str,
        prefix: str,
        local_dir: str,
        check_interval_seconds: int,
        file_extensions: tuple[str, ...],
    ) -> None:
        self.enabled = enabled
        self.bucket = bucket
        self.prefix = prefix
        self.local_dir = Path(local_dir)
        self.check_interval_seconds = check_interval_seconds
        self.file_extensions = file_extensions

        self._lock = threading.Lock()
        self._last_checked = 0.0
        self._active_remote_version = ""
        self._s3_client = boto3.client("s3") if enabled else None

        if enabled:
            self.local_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "S3ModelSync":
        enabled = os.getenv("AUTO_MODEL_SYNC", "false").lower() == "true"
        bucket = os.getenv("S3_MODEL_BUCKET", "").strip()
        prefix = os.getenv("S3_MODEL_PREFIX", "").strip()
        local_dir = os.getenv("MODEL_LOCAL_DIR", "models").strip()
        interval_raw = os.getenv("MODEL_SYNC_INTERVAL_SECONDS", "60").strip()
        extensions_raw = os.getenv("MODEL_FILE_EXTENSIONS", ".h5,.keras").strip()

        try:
            interval_seconds = max(int(interval_raw), 10)
        except ValueError:
            interval_seconds = 60

        file_extensions = tuple(
            ext.strip().lower() for ext in extensions_raw.split(",") if ext.strip()
        ) or (".h5", ".keras")

        # Keep runtime simple: if required fields are missing, auto-sync is disabled.
        if enabled and (not bucket or not prefix):
            LOGGER.warning(
                "AUTO_MODEL_SYNC is enabled but S3_MODEL_BUCKET/S3_MODEL_PREFIX are missing. Disabling sync."
            )
            enabled = False

        return cls(
            enabled=enabled,
            bucket=bucket,
            prefix=prefix,
            local_dir=local_dir,
            check_interval_seconds=interval_seconds,
            file_extensions=file_extensions,
        )

    def maybe_refresh(self, inference_service: Any) -> bool:
        if not self.enabled:
            return False

        now = time.time()
        if now - self._last_checked < self.check_interval_seconds:
            return False

        with self._lock:
            now = time.time()
            if now - self._last_checked < self.check_interval_seconds:
                return False

            self._last_checked = now

            latest = self._get_latest_model_object()
            if latest is None:
                LOGGER.warning("No model files found in s3://%s/%s", self.bucket, self.prefix)
                return False

            remote_key = str(latest.get("Key", ""))
            remote_etag = str(latest.get("ETag", "")).strip('"')
            remote_version = f"{remote_key}:{remote_etag}"

            if remote_version == self._active_remote_version and inference_service.model is not None:
                return False

            local_model_path = self.local_dir / Path(remote_key).name

            LOGGER.info("Downloading latest model from s3://%s/%s", self.bucket, remote_key)
            self._s3_client.download_file(self.bucket, remote_key, str(local_model_path))

            inference_service.set_model_path(str(local_model_path))
            inference_service.load(raise_if_missing=True)

            self._active_remote_version = remote_version
            LOGGER.info("Model updated to %s", local_model_path)
            return True

    def _get_latest_model_object(self) -> dict[str, Any] | None:
        try:
            response = self._s3_client.list_objects_v2(Bucket=self.bucket, Prefix=self.prefix)
        except (BotoCoreError, ClientError) as exc:
            LOGGER.warning("Failed to query S3 for model list: %s", exc)
            return None

        objects = response.get("Contents", [])
        filtered = [
            obj
            for obj in objects
            if str(obj.get("Key", "")).lower().endswith(self.file_extensions)
        ]

        if not filtered:
            return None

        return max(filtered, key=lambda x: x["LastModified"])
