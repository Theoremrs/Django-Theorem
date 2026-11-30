"""Tenant-bound artifacts backed by provider-neutral S3-compatible storage."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, TypeVar
from uuid import UUID, uuid4

import boto3
import pyarrow as pa
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from django.conf import settings


ARROW_IPC_CONTENT_TYPE = "application/vnd.apache.arrow.stream"
GZIP_CONTENT_TYPE = "application/gzip"
SHA256_PREFIX = "sha256:"


class ArtifactConfigurationError(RuntimeError):
    """The trusted control-plane process lacks usable object-storage settings."""


class ArtifactValidationError(ValueError):
    """A key, digest, or Arrow payload violates the offload artifact contract."""


class ArtifactStorageError(RuntimeError):
    """The object store could not complete an otherwise valid artifact operation."""


class ArtifactPublicationUnavailable(ArtifactStorageError):
    """The object store could not resolve an attempted immutable publication."""


class ArtifactNotFoundError(ArtifactStorageError):
    """The admitted artifact key does not exist in object storage."""


@dataclass(frozen=True)
class StoredArrowArtifact:
    artifact_key: str
    payload_digest: str
    schema_json: str
    rows: int
    version_id: str = ""
    byte_length: int = 0
    media_type: str = ARROW_IPC_CONTENT_TYPE


@dataclass(frozen=True)
class StoredContentArtifact:
    artifact_key: str
    payload_digest: str
    media_type: str
    byte_length: int
    version_id: str = ""


OffloadArtifact = TypeVar("OffloadArtifact", StoredArrowArtifact, StoredContentArtifact)


@dataclass(frozen=True)
class WebObjectDescriptor:
    """Wire-compatible with RustyWeb WebObjectRef; never contains credentials."""

    digest: str
    object_key: str
    media_type: str
    byte_length: int
    snapshot_id: str
    scope: dict[str, str]
    encoding: str | None = None


def sha256_digest(payload: bytes) -> str:
    return f"{SHA256_PREFIX}{hashlib.sha256(payload).hexdigest()}"


def is_sha256_digest(value: str) -> bool:
    if not isinstance(value, str) or not value.startswith(SHA256_PREFIX):
        return False
    digest = value.removeprefix(SHA256_PREFIX)
    return len(digest) == 64 and all(
        character in "0123456789abcdef" for character in digest
    )


def arrow_schema_json(schema: pa.Schema) -> str:
    """Return a deterministic, wire-friendly representation of an Arrow schema."""
    metadata = {
        key.decode("utf-8", errors="replace"): value.decode("utf-8", errors="replace")
        for key, value in sorted((schema.metadata or {}).items())
    }
    return json.dumps(
        {
            "fields": [
                {
                    "name": field.name,
                    "type": str(field.type),
                    "nullable": field.nullable,
                }
                for field in schema
            ],
            "metadata": metadata,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def encode_arrow_ipc(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue().to_pybytes()


def decode_arrow_ipc(payload: bytes) -> pa.Table:
    try:
        return pa.ipc.open_stream(pa.py_buffer(payload)).read_all()
    except (pa.ArrowException, ValueError, OSError) as exc:
        raise ArtifactValidationError(
            "artifact is not a valid Arrow IPC stream"
        ) from exc


class ArtifactStore:
    """Owns trusted S3 access and emits one-object capability URLs for workers."""

    def __init__(
        self,
        *,
        endpoint_url: str,
        access_key_id: str,
        secret_access_key: str,
        region: str,
        bucket: str,
        presign_seconds: int,
        max_bytes: int,
        client: Any | None = None,
        download_client: Any | None = None,
    ) -> None:
        values = {
            "ARTIFACT_S3_ENDPOINT_URL": endpoint_url,
            "ARTIFACT_S3_ACCESS_KEY_ID": access_key_id,
            "ARTIFACT_S3_SECRET_ACCESS_KEY": secret_access_key,
            "ARTIFACT_S3_REGION": region,
            "ARTIFACT_S3_BUCKET": bucket,
        }
        missing = [name for name, value in values.items() if not value.strip()]
        if missing:
            raise ArtifactConfigurationError(f"missing {', '.join(missing)}")
        if presign_seconds <= 0 or max_bytes <= 0:
            raise ArtifactConfigurationError(
                "artifact expiry and maximum bytes must be positive"
            )

        self.download_client = download_client
        self.bucket = bucket
        self.presign_seconds = presign_seconds
        self.max_bytes = max_bytes
        self.client = client or boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            region_name=region,
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            # S3-compatible providers may present TLS for the endpoint hostname. Keep
            # the bucket in the URL path rather than making it a subdomain.
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        )

    @classmethod
    def from_settings(cls) -> "ArtifactStore":
        download_client = None
        if (
            settings.ARTIFACT_DOWNLOAD_S3_ACCESS_KEY_ID
            and settings.ARTIFACT_DOWNLOAD_S3_SECRET_ACCESS_KEY
        ):
            download_client = boto3.client(
                "s3", endpoint_url=settings.ARTIFACT_S3_ENDPOINT_URL,
                region_name=settings.ARTIFACT_S3_REGION,
                aws_access_key_id=settings.ARTIFACT_DOWNLOAD_S3_ACCESS_KEY_ID,
                aws_secret_access_key=settings.ARTIFACT_DOWNLOAD_S3_SECRET_ACCESS_KEY,
                config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
            )
        return cls(
            download_client=download_client,
            endpoint_url=settings.ARTIFACT_S3_ENDPOINT_URL,
            access_key_id=settings.ARTIFACT_S3_ACCESS_KEY_ID,
            secret_access_key=settings.ARTIFACT_S3_SECRET_ACCESS_KEY,
            region=settings.ARTIFACT_S3_REGION,
            bucket=settings.ARTIFACT_S3_BUCKET,
            presign_seconds=settings.ARTIFACT_PRESIGN_SECONDS,
            max_bytes=settings.ARTIFACT_MAX_BYTES,
        )

    @staticmethod
    def tenant_prefix(tenant_id: UUID) -> str:
        return f"tenants/{tenant_id}/"

    def validate_key(self, tenant_id: UUID, artifact_key: str) -> str:
        if not isinstance(artifact_key, str) or not artifact_key:
            raise ArtifactValidationError("artifact_key is required")
        if (
            len(artifact_key) > 512
            or "\\" in artifact_key
            or ".." in artifact_key.split("/")
        ):
            raise ArtifactValidationError("artifact_key is malformed")
        if not artifact_key.startswith(self.tenant_prefix(tenant_id)):
            raise ArtifactValidationError(
                "artifact_key is outside the admitted tenant prefix"
            )
        return artifact_key

    @staticmethod
    def _storage_call(action: str, call):
        """Hide provider details while preserving a controlled failure boundary."""
        try:
            return call()
        except (BotoCoreError, ClientError) as exc:
            raise ArtifactStorageError(f"artifact storage {action} failed") from exc

    def write_web_content(
        self,
        tenant_id: UUID,
        snapshot_id: str,
        payload: bytes,
        *,
        media_type: str,
        kind: str = "text",
    ) -> WebObjectDescriptor:
        """Write tenant-bound captured bytes and verify the content identity."""
        if kind not in {"raw", "text", "captures"} or not snapshot_id.strip():
            raise ArtifactValidationError("web content scope is malformed")
        if not media_type.strip() or len(payload) > self.max_bytes:
            raise ArtifactValidationError("web content media type or size is invalid")
        digest = sha256_digest(payload)
        key = f"{self.tenant_prefix(tenant_id)}web/{kind}/{self._content_digest(digest)}"
        self.validate_key(tenant_id, key)
        self._storage_call(
            "write web content",
            lambda: self.client.put_object(
                Bucket=self.bucket, Key=key, Body=payload, ContentType=media_type
            ),
        )
        if sha256_digest(self.get_bytes(tenant_id, key)) != digest:
            raise ArtifactValidationError("web content readback digest mismatch")
        return WebObjectDescriptor(
            digest=digest,
            object_key=key,
            media_type=media_type,
            byte_length=len(payload),
            snapshot_id=snapshot_id,
            scope={"visibility": "tenant", "tenant_id": str(tenant_id)},
        )

    def read_web_content(
        self, tenant_id: UUID, descriptor: WebObjectDescriptor
    ) -> bytes:
        if descriptor.scope != {"visibility": "tenant", "tenant_id": str(tenant_id)}:
            raise ArtifactValidationError("web content tenant scope mismatch")
        digest = self._content_digest(descriptor.digest)
        allowed = {
            f"{self.tenant_prefix(tenant_id)}web/{kind}/{digest}"
            for kind in {"raw", "text", "captures"}
        }
        if descriptor.object_key not in allowed or descriptor.encoding is not None:
            raise ArtifactValidationError("web content descriptor is invalid")
        payload = self.get_bytes(tenant_id, descriptor.object_key)
        if len(payload) != descriptor.byte_length or sha256_digest(payload) != descriptor.digest:
            raise ArtifactValidationError("web content digest or length mismatch")
        return payload

    def allocate_input_key(self, tenant_id: UUID) -> str:
        return f"{self.tenant_prefix(tenant_id)}inputs/{uuid4()}.arrow"

    def allocate_content_key(self, tenant_id: UUID, payload_digest: str) -> str:
        """Content-addressed upload key: the same bytes always land on one key."""
        digest = self._content_digest(payload_digest)
        return f"{self.tenant_prefix(tenant_id)}content/{digest}"

    def output_key(
        self, tenant_id: UUID, operation_id: str, *, extension: str = "arrow"
    ) -> str:
        operation_hash = hashlib.sha256(operation_id.encode("utf-8")).hexdigest()
        return f"{self.tenant_prefix(tenant_id)}outputs/{operation_hash}.{extension}"

    @staticmethod
    def _content_digest(value: str) -> str:
        if not is_sha256_digest(value):
            raise ArtifactValidationError("artifact identity must be a sha256 digest")
        return value.removeprefix(SHA256_PREFIX)

    def competence_artifact_key(
        self,
        tenant_id: UUID,
        project_id: UUID,
        candidate_id: str,
        artifact_kind: str,
        payload_digest: str,
    ) -> str:
        if not candidate_id.strip() or artifact_kind not in {
            "scorer_model",
            "prior_pack",
        }:
            raise ArtifactValidationError("competence artifact scope is malformed")
        candidate_hash = hashlib.sha256(candidate_id.encode("utf-8")).hexdigest()
        digest = self._content_digest(payload_digest)
        return (
            f"{self.tenant_prefix(tenant_id)}projects/{project_id}/competence/"
            f"{candidate_hash}/{artifact_kind}/{digest}"
        )

    def render_artifact_key(
        self, tenant_id: UUID, payload_digest: str, extension: str
    ) -> str:
        if extension not in {"png", "svg"}:
            raise ArtifactValidationError("render extension is not allowed")
        digest = self._content_digest(payload_digest)
        return f"{self.tenant_prefix(tenant_id)}renders/{digest}.{extension}"

    def rl_artifact_key(
        self,
        tenant_id: UUID,
        run_id: UUID,
        artifact_name: str,
        payload_digest: str,
    ) -> str:
        allowed = set("abcdefghijklmnopqrstuvwxyz0123456789-_.")
        if (
            not artifact_name
            or len(artifact_name) > 128
            or any(character not in allowed for character in artifact_name)
        ):
            raise ArtifactValidationError("RL artifact name is malformed")
        digest = self._content_digest(payload_digest)
        return f"{self.tenant_prefix(tenant_id)}rl/{run_id}/{artifact_name}/{digest}"

    def write_rl_content(
        self,
        tenant_id: UUID,
        run_id: UUID,
        artifact_name: str,
        payload: bytes,
        *,
        media_type: str,
    ) -> StoredContentArtifact:
        allowed_types = {
            "application/json",
            "application/jsonl",
            "text/csv",
            "text/plain",
            "application/pdf",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "text/html",
            "message/rfc822",
            "image/png",
            "image/jpeg",
            "image/tiff",
            "image/webp",
            "application/toml",
        }
        if media_type not in allowed_types:
            raise ArtifactValidationError("RL artifact media type is not allowed")
        if not payload or len(payload) > self.max_bytes:
            raise ArtifactValidationError(
                "RL artifact must be non-empty and within ARTIFACT_MAX_BYTES"
            )
        payload_digest = sha256_digest(payload)
        key = self.rl_artifact_key(
            tenant_id,
            run_id,
            artifact_name,
            payload_digest,
        )
        self._storage_call(
            "write RL artifact",
            lambda: self.client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=payload,
                ContentType=media_type,
            ),
        )
        if sha256_digest(self.get_bytes(tenant_id, key)) != payload_digest:
            raise ArtifactValidationError(
                "RL artifact readback does not match published digest"
            )
        return StoredContentArtifact(
            artifact_key=key,
            payload_digest=payload_digest,
            media_type=media_type,
            byte_length=len(payload),
        )

    def write_render_artifact(
        self, tenant_id: UUID, payload: bytes, *, media_type: str
    ) -> StoredContentArtifact:
        extensions = {"image/png": "png", "image/svg+xml": "svg"}
        extension = extensions.get(media_type)
        if extension is None:
            raise ArtifactValidationError("render media type is not allowed")
        if not payload or len(payload) > self.max_bytes:
            raise ArtifactValidationError(
                "render artifact must be non-empty and within ARTIFACT_MAX_BYTES"
            )
        payload_digest = sha256_digest(payload)
        key = self.render_artifact_key(tenant_id, payload_digest, extension)
        self._storage_call(
            "write render artifact",
            lambda: self.client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=payload,
                ContentType=media_type,
            ),
        )
        if self.get_bytes(tenant_id, key) != payload:
            raise ArtifactValidationError(
                "render artifact readback does not match published bytes"
            )
        return StoredContentArtifact(
            artifact_key=key,
            payload_digest=payload_digest,
            media_type=media_type,
            byte_length=len(payload),
        )

    def validate_competence_key(
        self,
        tenant_id: UUID,
        project_id: UUID,
        candidate_id: str,
        artifact_key: str,
    ) -> str:
        key = self.validate_key(tenant_id, artifact_key)
        candidate_hash = hashlib.sha256(candidate_id.encode("utf-8")).hexdigest()
        prefix = (
            f"{self.tenant_prefix(tenant_id)}projects/{project_id}/competence/"
            f"{candidate_hash}/"
        )
        if not key.startswith(prefix):
            raise ArtifactValidationError(
                "artifact_key is outside the admitted competence project/candidate scope"
            )
        return key

    def write_competence_artifact(
        self,
        tenant_id: UUID,
        project_id: UUID,
        candidate_id: str,
        artifact_kind: str,
        payload: bytes,
        media_type: str,
    ) -> StoredContentArtifact:
        expected_media_types = {
            "scorer_model": "application/vnd.theorem.competence-scorer+json",
            "prior_pack": "application/vnd.theorem.prior-pack+json",
        }
        if expected_media_types.get(artifact_kind) != media_type:
            raise ArtifactValidationError(
                "competence artifact kind and media type do not match"
            )
        if not payload or len(payload) > self.max_bytes:
            raise ArtifactValidationError(
                "competence artifact must be non-empty and within ARTIFACT_MAX_BYTES"
            )
        payload_digest = sha256_digest(payload)
        key = self.competence_artifact_key(
            tenant_id,
            project_id,
            candidate_id,
            artifact_kind,
            payload_digest,
        )
        self._storage_call(
            "write competence artifact",
            lambda: self.client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=payload,
                ContentType=media_type,
            ),
        )
        recovered = self.get_bytes(tenant_id, key)
        if recovered != payload:
            raise ArtifactValidationError(
                "competence artifact readback does not match published bytes"
            )
        return StoredContentArtifact(
            artifact_key=key,
            payload_digest=payload_digest,
            media_type=media_type,
            byte_length=len(payload),
        )

    def delete_competence_artifact(
        self,
        tenant_id: UUID,
        project_id: UUID,
        candidate_id: str,
        artifact_key: str,
    ) -> None:
        key = self.validate_competence_key(
            tenant_id,
            project_id,
            candidate_id,
            artifact_key,
        )
        self._storage_call(
            "delete",
            lambda: self.client.delete_object(Bucket=self.bucket, Key=key),
        )

    def delete_artifact(self, tenant_id: UUID, artifact_key: str) -> None:
        """Delete one explicitly named artifact within the admitted tenant."""
        key = self.validate_key(tenant_id, artifact_key)
        self._storage_call(
            "delete",
            lambda: self.client.delete_object(Bucket=self.bucket, Key=key),
        )

    def presign_get(self, tenant_id: UUID, artifact_key: str, *, version_id: str = "") -> str:
        key = self.validate_key(tenant_id, artifact_key)
        params = {"Bucket": self.bucket, "Key": key}
        signer = self.client
        if version_id:
            if self.download_client is None:
                raise ArtifactConfigurationError("versioned artifact download signer is unavailable")
            signer = self.download_client
            params["VersionId"] = version_id
        return self._storage_call(
            "presign GET",
            lambda: signer.generate_presigned_url(
                "get_object", Params=params, ExpiresIn=self.presign_seconds, HttpMethod="GET",
            ),
        )

    def presign_put(self, tenant_id: UUID, artifact_key: str) -> str:
        return self.presign_put_content(
            tenant_id,
            artifact_key,
            content_type=ARROW_IPC_CONTENT_TYPE,
        )

    def presign_put_content(
        self,
        tenant_id: UUID,
        artifact_key: str,
        *,
        content_type: str,
    ) -> str:
        key = self.validate_key(tenant_id, artifact_key)
        if key.startswith(self.tenant_prefix(tenant_id) + "sealed/"):
            raise ArtifactValidationError("sealed artifacts do not accept upload grants")
        if content_type not in {
            ARROW_IPC_CONTENT_TYPE,
            GZIP_CONTENT_TYPE,
            "application/json",
            "application/jsonl",
            "text/csv",
            "text/plain",
        }:
            raise ArtifactValidationError("artifact upload content type is not allowed")
        return self._storage_call(
            "presign PUT",
            lambda: self.client.generate_presigned_url(
                "put_object",
                Params={
                    "Bucket": self.bucket,
                    "Key": key,
                    "ContentType": content_type,
                },
                ExpiresIn=self.presign_seconds,
                HttpMethod="PUT",
            ),
        )

    def get_bytes(self, tenant_id: UUID, artifact_key: str) -> bytes:
        payload, _, _ = self._read_object(tenant_id, artifact_key)
        return payload

    def _read_object(self, tenant_id: UUID, artifact_key: str, version_id: str = "") -> tuple[bytes, str, str]:
        params = {"Bucket": self.bucket, "Key": self.validate_key(tenant_id, artifact_key)}
        if version_id:
            params["VersionId"] = version_id
        try:
            response = self.client.get_object(**params)
            body = response["Body"]
            try:
                length = response.get("ContentLength")
                if length is not None and int(length) > self.max_bytes:
                    raise ArtifactValidationError("artifact exceeds ARTIFACT_MAX_BYTES")
                payload = body.read(self.max_bytes + 1)
                if len(payload) > self.max_bytes:
                    raise ArtifactValidationError("artifact exceeds ARTIFACT_MAX_BYTES")
                if length is not None and len(payload) != int(length):
                    raise ArtifactValidationError("artifact length differs from object metadata")
                return payload, response.get("ContentType", ""), response.get("VersionId", "")
            finally:
                body.close()
        except ClientError as exc:
            error = exc.response.get("Error", {})
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if error.get("Code") in {"NoSuchKey", "NotFound", "404"} or status == 404:
                raise ArtifactNotFoundError("artifact storage object is missing") from exc
            raise ArtifactStorageError("artifact storage read failed") from exc
        except BotoCoreError as exc:
            raise ArtifactStorageError("artifact storage read failed") from exc

    def read_content(
        self,
        tenant_id: UUID,
        artifact_key: str,
        *,
        expected_digest: str,
        media_type: str,
    ) -> StoredContentArtifact:
        """Read an opaque content artifact and prove it holds the claimed bytes."""
        payload = self.get_bytes(tenant_id, artifact_key)
        actual_digest = sha256_digest(payload)
        if actual_digest != expected_digest:
            raise ArtifactValidationError(
                "artifact payload digest does not match the descriptor"
            )
        return StoredContentArtifact(
            artifact_key=artifact_key,
            payload_digest=actual_digest,
            media_type=media_type,
            byte_length=len(payload),
        )

    def read_arrow(
        self,
        tenant_id: UUID,
        artifact_key: str,
        *,
        expected_digest: str = "",
        expected_schema_json: str = "",
        expected_rows: int | None = None,
    ) -> StoredArrowArtifact:
        payload = self.get_bytes(tenant_id, artifact_key)
        return self._describe_arrow(
            artifact_key, payload, expected_digest, expected_schema_json, expected_rows
        )

    @staticmethod
    def _describe_arrow(
        artifact_key: str, payload: bytes, expected_digest: str,
        expected_schema_json: str, expected_rows: int | None,
    ) -> StoredArrowArtifact:
        actual_digest = sha256_digest(payload)
        if expected_digest and actual_digest != expected_digest:
            raise ArtifactValidationError(
                "artifact payload digest does not match the descriptor"
            )
        table = decode_arrow_ipc(payload)
        schema_json = arrow_schema_json(table.schema)
        if expected_schema_json and schema_json != expected_schema_json:
            raise ArtifactValidationError(
                "artifact schema does not match the descriptor"
            )
        if expected_rows is not None and table.num_rows != expected_rows:
            raise ArtifactValidationError(
                "artifact row count does not match the descriptor"
            )
        return StoredArrowArtifact(
            artifact_key=artifact_key,
            payload_digest=actual_digest,
            schema_json=schema_json,
            rows=table.num_rows,
        )

    def seal_offload_arrow_result(
        self, tenant_id: UUID, job_id: UUID, staging: str, *, expected_digest: str,
        expected_schema_json: str, expected_rows: int | None,
    ) -> StoredArrowArtifact:
        def describe(payload: bytes, key: str) -> StoredArrowArtifact:
            return self._describe_arrow(key, payload, expected_digest, expected_schema_json, expected_rows)

        return self._seal_offload_result(
            tenant_id, job_id, staging, expected_digest, ARROW_IPC_CONTENT_TYPE, describe
        )

    def seal_offload_content_result(
        self, tenant_id: UUID, job_id: UUID, staging: str, *, expected_digest: str, expected_size: int,
    ) -> StoredContentArtifact:
        def describe(payload: bytes, key: str) -> StoredContentArtifact:
            if len(payload) != expected_size:
                raise ArtifactValidationError("artifact length differs from the worker descriptor")
            return StoredContentArtifact(key, expected_digest, GZIP_CONTENT_TYPE, len(payload))

        return self._seal_offload_result(tenant_id, job_id, staging, expected_digest, GZIP_CONTENT_TYPE, describe)

    def _seal_offload_result(
        self, tenant_id: UUID, job_id: UUID, staging: str, digest: str, media_type: str,
        describe: Callable[[bytes, str], OffloadArtifact],
    ) -> OffloadArtifact:
        if self.download_client is None:
            raise ArtifactConfigurationError("immutable offload results require a versioned download signer")
        if not is_sha256_digest(digest):
            raise ArtifactValidationError("invalid immutable artifact digest")
        key = f"{self.tenant_prefix(tenant_id)}sealed/offload/{job_id}/{digest.removeprefix(SHA256_PREFIX)}"

        def verified(version_id: str = "") -> OffloadArtifact:
            payload, actual_media, observed_version = self._read_object(tenant_id, key, version_id)
            if (not isinstance(observed_version, str) or not 0 < len(observed_version) <= 1024
                    or observed_version == "null" or (version_id and observed_version != version_id)):
                raise ArtifactValidationError("immutable results require a retained object version")
            if actual_media != media_type or sha256_digest(payload) != digest:
                raise ArtifactValidationError("sealed artifact differs from the expected bytes or media type")
            return replace(describe(payload, key), version_id=observed_version, byte_length=len(payload))

        try:
            return verified()
        except ArtifactNotFoundError:
            pass
        except ArtifactStorageError as exc:
            raise ArtifactPublicationUnavailable("could not observe sealed result") from exc
        try:
            payload, actual_media, _ = self._read_object(tenant_id, staging)
        except ArtifactNotFoundError:
            raise
        except ArtifactStorageError as exc:
            raise ArtifactPublicationUnavailable("could not observe the staged result") from exc
        if actual_media != media_type or sha256_digest(payload) != digest:
            raise ArtifactValidationError("staged artifact differs from the expected bytes or media type")
        describe(payload, key)
        try:
            created = self.client.put_object(
                Bucket=self.bucket, Key=key, Body=payload, ContentType=media_type, IfNoneMatch="*",
            )
        except ClientError as exc:
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
            if 400 <= status < 500 and status not in {408, 409, 412, 429}:
                raise ArtifactStorageError("object store declined immutable publication") from exc
            created = {}
        except BotoCoreError:
            # A transport failure can follow an acknowledged create at the store.
            created = {}
        del payload
        try:
            return verified(created.get("VersionId", ""))
        except ArtifactStorageError as exc:
            raise ArtifactPublicationUnavailable("immutable publication awaits reconciliation") from exc

    def read_table(
        self,
        tenant_id: UUID,
        artifact_key: str,
        *,
        expected_digest: str = "",
        expected_schema_json: str = "",
        expected_rows: int | None = None,
    ) -> pa.Table:
        payload = self.get_bytes(tenant_id, artifact_key)
        actual_digest = sha256_digest(payload)
        if expected_digest and actual_digest != expected_digest:
            raise ArtifactValidationError(
                "artifact payload digest does not match the descriptor"
            )
        table = decode_arrow_ipc(payload)
        schema_json = arrow_schema_json(table.schema)
        if expected_schema_json and schema_json != expected_schema_json:
            raise ArtifactValidationError(
                "artifact schema does not match the descriptor"
            )
        if expected_rows is not None and table.num_rows != expected_rows:
            raise ArtifactValidationError(
                "artifact row count does not match the descriptor"
            )
        return table

    def write_table(
        self, tenant_id: UUID, artifact_key: str, table: pa.Table
    ) -> StoredArrowArtifact:
        key = self.validate_key(tenant_id, artifact_key)
        payload = encode_arrow_ipc(table)
        if len(payload) > self.max_bytes:
            raise ArtifactValidationError("artifact exceeds ARTIFACT_MAX_BYTES")
        self._storage_call(
            "write",
            lambda: self.client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=payload,
                ContentType=ARROW_IPC_CONTENT_TYPE,
            ),
        )
        return StoredArrowArtifact(
            artifact_key=key,
            payload_digest=sha256_digest(payload),
            schema_json=arrow_schema_json(table.schema),
            rows=table.num_rows,
        )
