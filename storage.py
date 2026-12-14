"""Cloud and local storage abstraction for SalesSphere (LOCAL, MOCK S3, and LIVE AWS S3)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import boto3
from boto3.exceptions import Boto3Error
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError

try:
    from moto import mock_aws as _moto_mock_aws
except ImportError:  # pragma: no cover - optional only if moto not installed
    _moto_mock_aws = None


class StorageError(RuntimeError):
    """Raised when a storage operation fails."""


VALID_BACKENDS = {"local", "mock_s3", "s3"}


class StorageManager:
    """Handles dataset, model artifact, and evaluation report storage across LOCAL, MOCK S3, and LIVE AWS S3."""

    def __init__(
        self,
        backend: Optional[str] = None,
        aws_region: Optional[str] = None,
        bucket_name: Optional[str] = None,
        data_dir: Optional[str | Path] = None,
        artifacts_dir: Optional[str | Path] = None,
        s3_client: Any = None,
        fallback_to_local: bool = False,
    ) -> None:
        raw_backend = (backend or os.getenv("STORAGE_BACKEND", "local")).strip().lower()
        self.backend = raw_backend if raw_backend in VALID_BACKENDS else "local"
        self.aws_region = (aws_region or os.getenv("AWS_REGION", "ap-south-1")).strip()
        self.bucket_name = (bucket_name if bucket_name is not None else os.getenv("AWS_S3_BUCKET", "")).strip()
        self.data_dir = Path(data_dir or os.getenv("DATA_DIR", "data"))
        self.artifacts_dir = Path(artifacts_dir or os.getenv("ARTIFACTS_DIR", "artifacts"))
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.fallback_to_local = fallback_to_local
        self._s3_client = s3_client
        self._moto_ctx: Any = None

    @property
    def is_mock_s3(self) -> bool:
        return self.backend == "mock_s3"

    @property
    def is_live_s3(self) -> bool:
        return self.backend == "s3"

    @property
    def is_s3(self) -> bool:
        """True for any S3-compatible backend (simulated MOCK S3 or LIVE AWS S3)."""
        return self.backend in {"mock_s3", "s3"}

    @property
    def storage_mode(self) -> str:
        """Human-readable distinction between LOCAL, MOCK S3, and LIVE AWS S3."""
        if self.backend == "mock_s3":
            return "MOCK S3"
        if self.backend == "s3":
            return "LIVE AWS S3"
        return "LOCAL"

    @staticmethod
    def compute_sha256(file_path: str | Path) -> str:
        """Compute SHA-256 hex digest of a file for integrity verification."""
        h = hashlib.sha256()
        with Path(file_path).open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def close(self) -> None:
        """Stop any internal Moto mock context cleanly."""
        if self._moto_ctx is not None:
            self._moto_ctx.stop()
            self._moto_ctx = None
            self._s3_client = None

    def __enter__(self) -> "StorageManager":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def _get_s3_client(self) -> Any:
        if self._s3_client is not None:
            return self._s3_client

        if self.is_mock_s3:
            if _moto_mock_aws is None:
                raise StorageError("Moto is required for STORAGE_BACKEND='mock_s3'.")
            # Start an isolated Moto mock_aws context so real AWS is never contacted
            self._moto_ctx = _moto_mock_aws()
            self._moto_ctx.start()
            self._s3_client = boto3.client(
                "s3",
                region_name=self.aws_region,
                aws_access_key_id="moto-mock-access-key",
                aws_secret_access_key="moto-mock-secret-key",
                aws_session_token="moto-mock-session-token",
            )
            return self._s3_client

        # LIVE AWS S3 uses standard AWS credential provider chain (never hardcodes keys)
        self._s3_client = boto3.client("s3", region_name=self.aws_region)
        return self._s3_client

    def _validate_s3_config(self) -> None:
        if not self.bucket_name:
            raise StorageError(f"AWS_S3_BUCKET must be configured when STORAGE_BACKEND='{self.backend}'.")

    def create_bucket(self, bucket_name: Optional[str] = None) -> Dict[str, Any]:
        """Create a simulated S3 bucket (allowed only in MOCK S3 mode unless client is mocked)."""
        target_bucket = (bucket_name or self.bucket_name).strip()
        if not target_bucket:
            raise StorageError("Bucket name must be provided to create a bucket.")
        if not self.is_mock_s3 and self._s3_client is None:
            raise StorageError(
                "Bucket creation via StorageManager is restricted to MOCK S3 mode to prevent provisioning live AWS resources."
            )

        client = self._get_s3_client()
        try:
            params: Dict[str, Any] = {"Bucket": target_bucket}
            if self.aws_region != "us-east-1":
                params["CreateBucketConfiguration"] = {"LocationConstraint": self.aws_region}
            client.create_bucket(**params)
            self.bucket_name = target_bucket
            return {
                "mode": self.storage_mode,
                "bucket": target_bucket,
                "region": self.aws_region,
                "created": True,
            }
        except (ClientError, BotoCoreError) as exc:
            raise StorageError(f"Failed to create simulated S3 bucket '{target_bucket}': {exc}") from exc

    def ensure_bucket(self) -> Dict[str, Any]:
        """Verify bucket exists, or create it automatically when running in MOCK S3 mode."""
        self._validate_s3_config()
        client = self._get_s3_client()
        try:
            client.head_bucket(Bucket=self.bucket_name)
            return {"mode": self.storage_mode, "bucket": self.bucket_name, "exists": True, "created": False}
        except ClientError as exc:
            error_code = str(exc.response.get("Error", {}).get("Code", ""))
            if self.is_mock_s3 and error_code in {"404", "NoSuchBucket", "NotFound"}:
                created = self.create_bucket(self.bucket_name)
                return {"mode": self.storage_mode, "bucket": self.bucket_name, "exists": True, "created": created["created"]}
            raise StorageError(f"S3 bucket check failed for '{self.bucket_name}': {exc}") from exc
        except (NoCredentialsError, BotoCoreError) as exc:
            raise StorageError(f"S3 bucket check failed for '{self.bucket_name}': {exc}") from exc

    def get_status(self) -> Dict[str, Any]:
        """Return non-sensitive storage configuration and connectivity status."""
        status: Dict[str, Any] = {
            "mode": self.storage_mode,
            "backend": self.backend,
            "is_mock": self.is_mock_s3,
            "fallback_to_local": self.fallback_to_local,
            "aws_region": self.aws_region,
            "bucket_configured": bool(self.bucket_name),
            "bucket_name": self.bucket_name if self.bucket_name else None,
            "data_dir": str(self.data_dir),
            "artifacts_dir": str(self.artifacts_dir),
            "s3_connected": False,
            "message": "Using LOCAL filesystem storage.",
        }
        if self.is_s3:
            if not self.bucket_name:
                status["message"] = f"{self.storage_mode} selected, but AWS_S3_BUCKET is not set."
                return status
            try:
                client = self._get_s3_client()
                client.head_bucket(Bucket=self.bucket_name)
                status["s3_connected"] = True
                status["message"] = f"[{self.storage_mode}] Connected to bucket '{self.bucket_name}' ({self.aws_region})."
            except NoCredentialsError:
                status["message"] = f"[{self.storage_mode}] AWS credentials not found in standard credential chain."
            except (ClientError, BotoCoreError) as exc:
                status["message"] = f"[{self.storage_mode}] Bucket connectivity check failed: {exc}"
        return status

    def _local_store(self, src: Path, target_dir: Path) -> Dict[str, Any]:
        dest = target_dir / src.name
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        return {
            "mode": "LOCAL",
            "backend": "local",
            "location": str(dest),
            "sha256": self.compute_sha256(dest),
        }

    def upload_dataset(self, local_path: str | Path, remote_key: Optional[str] = None) -> Dict[str, Any]:
        """Store dataset in S3/Mock S3 or local data_dir (with optional local fallback)."""
        src = Path(local_path)
        if not src.exists():
            raise FileNotFoundError(f"Dataset file not found: {src}")
        key = remote_key or f"datasets/{src.name}"

        if not self.is_s3:
            return self._local_store(src, self.data_dir)

        try:
            self._validate_s3_config()
            sha = self.compute_sha256(src)
            self._get_s3_client().upload_file(
                str(src),
                self.bucket_name,
                key,
                ExtraArgs={"Metadata": {"sha256": sha}},
            )
            return {
                "mode": self.storage_mode,
                "backend": self.backend,
                "location": f"s3://{self.bucket_name}/{key}",
                "bucket": self.bucket_name,
                "key": key,
                "sha256": sha,
            }
        except (StorageError, NoCredentialsError, ClientError, BotoCoreError, Boto3Error) as exc:
            if self.fallback_to_local:
                fb = self._local_store(src, self.data_dir)
                fb["fallback_used"] = True
                fb["fallback_reason"] = str(exc)
                return fb
            raise StorageError(f"Failed to upload dataset to S3 ({self.storage_mode}): {exc}") from exc

    def download_dataset(self, remote_key: str, local_path: str | Path) -> Path:
        """Download dataset from S3/Mock S3 or copy from local data_dir."""
        dest = Path(local_path)
        dest.parent.mkdir(parents=True, exist_ok=True)

        if not self.is_s3:
            src = self.data_dir / Path(remote_key).name
            if not src.exists():
                raise FileNotFoundError(f"Local dataset not found: {src}")
            if src.resolve() != dest.resolve():
                shutil.copy2(src, dest)
            return dest

        try:
            self._validate_s3_config()
            self._get_s3_client().download_file(self.bucket_name, remote_key, str(dest))
            return dest
        except (StorageError, NoCredentialsError, ClientError, BotoCoreError, Boto3Error) as exc:
            if self.fallback_to_local:
                local_src = self.data_dir / Path(remote_key).name
                if local_src.exists():
                    if local_src.resolve() != dest.resolve():
                        shutil.copy2(local_src, dest)
                    return dest
            raise StorageError(f"Failed to download dataset from S3 ({self.storage_mode}): {exc}") from exc

    def upload_artifact(self, local_path: str | Path, remote_key: Optional[str] = None) -> Dict[str, Any]:
        """Upload a model artifact to S3/Mock S3 or local artifacts_dir."""
        src = Path(local_path)
        if not src.exists():
            raise FileNotFoundError(f"Artifact file not found: {src}")
        key = remote_key or f"artifacts/{src.name}"

        if not self.is_s3:
            return self._local_store(src, self.artifacts_dir)

        try:
            self._validate_s3_config()
            sha = self.compute_sha256(src)
            self._get_s3_client().upload_file(
                str(src),
                self.bucket_name,
                key,
                ExtraArgs={"Metadata": {"sha256": sha}},
            )
            return {
                "mode": self.storage_mode,
                "backend": self.backend,
                "location": f"s3://{self.bucket_name}/{key}",
                "bucket": self.bucket_name,
                "key": key,
                "sha256": sha,
            }
        except (StorageError, NoCredentialsError, ClientError, BotoCoreError, Boto3Error) as exc:
            if self.fallback_to_local:
                fb = self._local_store(src, self.artifacts_dir)
                fb["fallback_used"] = True
                fb["fallback_reason"] = str(exc)
                return fb
            raise StorageError(f"Failed to upload artifact to S3 ({self.storage_mode}): {exc}") from exc

    def download_artifact(self, remote_key: str, local_path: str | Path) -> Path:
        """Download a model artifact from S3/Mock S3 or copy from local artifacts_dir."""
        dest = Path(local_path)
        dest.parent.mkdir(parents=True, exist_ok=True)

        if not self.is_s3:
            src = self.artifacts_dir / Path(remote_key).name
            if not src.exists():
                raise FileNotFoundError(f"Local artifact not found: {src}")
            if src.resolve() != dest.resolve():
                shutil.copy2(src, dest)
            return dest

        try:
            self._validate_s3_config()
            self._get_s3_client().download_file(self.bucket_name, remote_key, str(dest))
            return dest
        except (StorageError, NoCredentialsError, ClientError, BotoCoreError, Boto3Error) as exc:
            if self.fallback_to_local:
                local_src = self.artifacts_dir / Path(remote_key).name
                if local_src.exists():
                    if local_src.resolve() != dest.resolve():
                        shutil.copy2(local_src, dest)
                    return dest
            raise StorageError(f"Failed to download artifact from S3 ({self.storage_mode}): {exc}") from exc

    def save_evaluation_report(
        self, report_data: Dict[str, Any], filename: str = "model_metrics.json"
    ) -> Dict[str, Any]:
        """Save evaluation JSON locally and optionally sync to S3/Mock S3."""
        local_path = self.artifacts_dir / filename
        payload = json.dumps(report_data, indent=2)
        local_path.write_text(payload, encoding="utf-8")
        sha = self.compute_sha256(local_path)

        if not self.is_s3:
            return {
                "mode": "LOCAL",
                "backend": "local",
                "location": str(local_path),
                "sha256": sha,
            }

        key = f"reports/{filename}"
        try:
            self._validate_s3_config()
            self._get_s3_client().put_object(
                Bucket=self.bucket_name,
                Key=key,
                Body=payload.encode("utf-8"),
                ContentType="application/json",
                Metadata={"sha256": sha},
            )
            return {
                "mode": self.storage_mode,
                "backend": self.backend,
                "location": f"s3://{self.bucket_name}/{key}",
                "bucket": self.bucket_name,
                "key": key,
                "local_path": str(local_path),
                "sha256": sha,
            }
        except (StorageError, NoCredentialsError, ClientError, BotoCoreError, Boto3Error) as exc:
            if self.fallback_to_local:
                return {
                    "mode": "LOCAL",
                    "backend": "local",
                    "location": str(local_path),
                    "sha256": sha,
                    "fallback_used": True,
                    "fallback_reason": str(exc),
                }
            raise StorageError(f"Failed to save evaluation report to S3 ({self.storage_mode}): {exc}") from exc

    def load_evaluation_report(
        self, filename: str = "model_metrics.json", prefer_remote: bool = False
    ) -> Dict[str, Any]:
        """Load evaluation JSON from local disk or S3/Mock S3."""
        local_path = self.artifacts_dir / filename
        if not self.is_s3 or (local_path.exists() and not prefer_remote):
            if not local_path.exists():
                raise FileNotFoundError(f"Evaluation report not found: {local_path}")
            return json.loads(local_path.read_text(encoding="utf-8"))

        key = f"reports/{filename}"
        try:
            self._validate_s3_config()
            resp = self._get_s3_client().get_object(Bucket=self.bucket_name, Key=key)
            content = resp["Body"].read().decode("utf-8")
            local_path.write_text(content, encoding="utf-8")
            return json.loads(content)
        except (StorageError, NoCredentialsError, ClientError, BotoCoreError, Boto3Error) as exc:
            if self.fallback_to_local and local_path.exists():
                return json.loads(local_path.read_text(encoding="utf-8"))
            raise StorageError(f"Failed to load evaluation report from S3 ({self.storage_mode}): {exc}") from exc

    def verify_remote_object_integrity(self, remote_key: str, local_path: str | Path) -> bool:
        """Verify downloaded/local file SHA-256 matches object metadata stored in S3/Mock S3."""
        self._validate_s3_config()
        expected_sha = self.compute_sha256(local_path)
        head = self._get_s3_client().head_object(Bucket=self.bucket_name, Key=remote_key)
        remote_sha = head.get("Metadata", {}).get("sha256")
        if not remote_sha:
            raise StorageError(f"Remote object '{remote_key}' has no sha256 metadata.")
        return expected_sha == remote_sha
