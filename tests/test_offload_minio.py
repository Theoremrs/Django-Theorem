"""Real S3 operation checks against explicitly configured disposable MinIO."""

import gzip
import os
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import httpx
import pyarrow as pa
import pytest
from botocore.exceptions import EndpointConnectionError
from django.test import Client

from apps.keys.mint import mint_api_key
from apps.orchestration import tasks
from apps.orchestration.artifacts import (
    ARROW_IPC_CONTENT_TYPE,
    GZIP_CONTENT_TYPE,
    ArtifactStore,
    arrow_schema_json,
    encode_arrow_ipc,
    sha256_digest,
)
from apps.orchestration.models import Job
from apps.tenancy.models import Tenant


@pytest.fixture
def minio_store(settings):
    endpoint = os.environ.get("THEOREM_TEST_MINIO_ENDPOINT", "")
    if not endpoint:
        pytest.skip("set THEOREM_TEST_MINIO_ENDPOINT for the disposable MinIO regression")
    assert urlsplit(endpoint).hostname in {"127.0.0.1", "::1", "localhost"}
    bucket = f"pc02-artifacts-{uuid4().hex}"
    settings.ARTIFACT_S3_ENDPOINT_URL = endpoint
    settings.ARTIFACT_S3_BUCKET = bucket
    settings.ARTIFACT_S3_REGION = "us-east-1"
    settings.ARTIFACT_S3_ACCESS_KEY_ID = os.environ["THEOREM_TEST_MINIO_ACCESS_KEY"]
    settings.ARTIFACT_S3_SECRET_ACCESS_KEY = os.environ["THEOREM_TEST_MINIO_SECRET_KEY"]
    settings.ARTIFACT_DOWNLOAD_S3_ACCESS_KEY_ID = os.environ["THEOREM_TEST_MINIO_READER_KEY"]
    settings.ARTIFACT_DOWNLOAD_S3_SECRET_ACCESS_KEY = os.environ["THEOREM_TEST_MINIO_READER_SECRET"]
    settings.ARTIFACT_IMMUTABLE_OFFLOAD_RESULTS = True
    settings.ARTIFACT_MAX_BYTES = 4096
    store = ArtifactStore.from_settings()
    store.client.create_bucket(Bucket=bucket)
    try:
        store.client.put_bucket_versioning(
            Bucket=bucket, VersioningConfiguration={"Status": "Enabled"}
        )
        yield store
    finally:
        for page in store.client.get_paginator("list_object_versions").paginate(Bucket=bucket):
            objects = [
                {"Key": item["Key"], "VersionId": item["VersionId"]}
                for item in page.get("Versions", []) + page.get("DeleteMarkers", [])
            ]
            if objects:
                store.client.delete_objects(Bucket=bucket, Delete={"Objects": objects})
        store.client.delete_bucket(Bucket=bucket)


def _job(scientific=False):
    tenant = Tenant.objects.create(slug=f"artifact-{uuid4().hex}")
    return Job.objects.create(
        tenant=tenant,
        operation="scientific_python.run" if scientific else "data_science.gnn.embed",
        operation_id=uuid4().hex,
        status=Job.Status.RUNNING,
    )


def _output(number, scientific=False):
    if scientific:
        payload = gzip.compress(f"fixture {number}".encode())
        return payload, {"payload_digest": sha256_digest(payload), "bytes": len(payload)}
    table = pa.table({"value": [number]})
    payload = encode_arrow_ipc(table)
    return payload, {
        "payload_digest": sha256_digest(payload),
        "schema_json": arrow_schema_json(table.schema),
        "rows": table.num_rows,
    }


def _download(job, *, tenant=None):
    key = mint_api_key(tenant or job.tenant, scopes=["offload:read"])
    return Client().get(
        f"/internal/offload/{job.id}", HTTP_AUTHORIZATION=f"Bearer {key.plaintext}"
    )


def _complete(job, store, staging_key, descriptor, *, scientific=False):
    return tasks._complete_runpod(
        job, store, staging_key, {"status": "COMPLETED", "output": {"output": descriptor}},
        is_scientific=scientific, remote_id="fixture-job", engine="runpod-serverless",
        image_digest="fixture-image",
    )


@pytest.mark.django_db
@pytest.mark.parametrize("scientific", [False, True], ids=["arrow", "gzip"])
def test_accepted_download_stays_pinned_after_staging_and_latest_version_change(
    minio_store, settings, monkeypatch, scientific
):
    store = minio_store
    job = _job(scientific)
    media_type = GZIP_CONTENT_TYPE if scientific else ARROW_IPC_CONTENT_TYPE
    staging_key = store.output_key(
        job.tenant_id, job.operation_id, extension="tar.gz" if scientific else "arrow"
    )
    upload_url = store.presign_put_content(job.tenant_id, staging_key, content_type=media_type)
    original, descriptor = _output(1, scientific)
    changed, changed_descriptor = _output(2, scientific)
    upload = httpx.put(upload_url, content=original, headers={"Content-Type": media_type})
    upload.raise_for_status()

    provenance = []
    monkeypatch.setattr(tasks, "_post_provenance", lambda job, **_kw: provenance.append(job.id))
    put_object = store.client.put_object
    swaps = []

    def swap_staging_after_validation(**object_params):
        if "/sealed/offload/" in object_params["Key"]:
            assert object_params["Body"] == original
            assert object_params["IfNoneMatch"] == "*"
            httpx.put(upload_url, content=changed, headers={"Content-Type": media_type}).raise_for_status()
            swaps.append(store.get_bytes(job.tenant_id, staging_key))
        return put_object(**object_params)

    monkeypatch.setattr(store.client, "put_object", swap_staging_after_validation)
    accepted = _complete(job, store, staging_key, descriptor, scientific=scientific)
    assert accepted["status"] == Job.Status.SUCCEEDED
    job.refresh_from_db()
    assert swaps == [changed]
    assert job.output_artifact_key != staging_key
    assert job.output_artifact_version_id and job.output_artifact_version_id != "null"
    assert job.output_artifact_byte_length == len(original)
    assert job.output_artifact_media_type == media_type
    assert job.output_payload_digest == descriptor["payload_digest"]

    replay = _complete(job, store, staging_key, descriptor, scientific=scientific)
    assert replay == accepted
    conflict = _complete(job, store, staging_key, changed_descriptor, scientific=scientific)
    assert conflict["status"] == "conflict"
    assert provenance == [job.id]
    assert tasks.cancel_job_task(str(job.pk))["status"] == Job.Status.SUCCEEDED
    job.refresh_from_db()
    assert job.status == Job.Status.SUCCEEDED
    assert swaps == [changed]

    # A later privileged write deliberately changes the latest sealed-key
    # version. The accepted download still selects its exact prior generation.
    put_object(Bucket=store.bucket, Key=job.output_artifact_key, Body=changed, ContentType=media_type)
    assert store.get_bytes(job.tenant_id, job.output_artifact_key) == changed
    settings.ARTIFACT_IMMUTABLE_OFFLOAD_RESULTS = False
    response = _download(job)
    assert response.status_code == 200
    output = response.json()["output"]
    assert output["payload_digest"] == sha256_digest(original)
    assert output["artifact_key"] == job.output_artifact_key
    query = parse_qs(urlsplit(output["download_url"]).query)
    assert query["versionId"] == [job.output_artifact_version_id]
    assert query["X-Amz-Credential"][0].split("/")[0] == settings.ARTIFACT_DOWNLOAD_S3_ACCESS_KEY_ID
    assert httpx.get(output["download_url"]).content == original
    assert httpx.put(output["download_url"], content=changed).status_code == 403
    assert httpx.get(f"{settings.ARTIFACT_S3_ENDPOINT_URL}/{store.bucket}/{job.output_artifact_key}").status_code == 403
    stranger = Tenant.objects.create(slug=f"artifact-other-{uuid4().hex}")
    assert _download(job, tenant=stranger).status_code == 404

    legacy = _job(scientific)
    legacy_key = store.output_key(legacy.tenant_id, legacy.operation_id)
    put_object(Bucket=store.bucket, Key=legacy_key, Body=changed, ContentType=media_type)
    Job.objects.filter(pk=legacy.pk).update(
        status=Job.Status.SUCCEEDED, output_artifact_key=legacy_key,
        output_payload_digest=sha256_digest(changed),
    )
    legacy_url = _download(legacy).json()["output"]["download_url"]
    assert "versionId" not in parse_qs(urlsplit(legacy_url).query)
    assert httpx.get(legacy_url).content == changed


@pytest.mark.django_db
@pytest.mark.parametrize("mismatch", ["rows", "digest", "media", "length", "oversize"])
def test_invalid_staged_bytes_never_publish_a_version(minio_store, monkeypatch, mismatch):
    store = minio_store
    scientific = mismatch == "length"
    job = _job(scientific)
    staging_key = store.output_key(job.tenant_id, job.operation_id)
    payload, descriptor = _output(1, scientific)
    media_type = GZIP_CONTENT_TYPE if scientific else ARROW_IPC_CONTENT_TYPE
    if mismatch == "rows":
        descriptor["rows"] = 2
    elif mismatch == "digest":
        descriptor["payload_digest"] = sha256_digest(b"different")
    elif mismatch == "media":
        media_type = "application/octet-stream"
    elif mismatch == "length":
        descriptor["bytes"] += 1
    else:
        payload += b"x" * store.max_bytes
    store.client.put_object(Bucket=store.bucket, Key=staging_key, Body=payload, ContentType=media_type)
    monkeypatch.setattr(tasks, "_post_provenance", lambda *_args, **_kw: pytest.fail("published invalid bytes"))

    assert _complete(job, store, staging_key, descriptor, scientific=scientific)["status"] == "failed"
    job.refresh_from_db()
    assert not job.output_artifact_key
    assert not job.output_artifact_version_id
    assert not store.client.list_objects_v2(
        Bucket=store.bucket, Prefix=f"tenants/{job.tenant_id}/sealed/offload/"
    ).get("Contents")


@pytest.mark.django_db
def test_lost_seal_acknowledgement_and_repeat_use_one_real_generation(minio_store, monkeypatch):
    store = minio_store
    job = _job()
    staging_key = store.output_key(job.tenant_id, job.operation_id)
    original, descriptor = _output(1)
    store.client.put_object(
        Bucket=store.bucket, Key=staging_key, Body=original, ContentType=ARROW_IPC_CONTENT_TYPE,
    )
    put_object = store.client.put_object
    attempted = []

    def lose_acknowledgement(**params):
        written = put_object(**params)
        attempted.append(written["VersionId"])
        raise EndpointConnectionError(endpoint_url="http://127.0.0.1")

    monkeypatch.setattr(store.client, "put_object", lose_acknowledgement)
    first = store.seal_offload_arrow_result(
        job.tenant_id, job.id, staging_key, expected_digest=descriptor["payload_digest"],
        expected_schema_json=descriptor["schema_json"], expected_rows=descriptor["rows"],
    )
    second = store.seal_offload_arrow_result(
        job.tenant_id, job.id, staging_key, expected_digest=descriptor["payload_digest"],
        expected_schema_json=descriptor["schema_json"], expected_rows=descriptor["rows"],
    )
    assert first == second
    assert attempted == [first.version_id]
    assert len(store.client.list_object_versions(Bucket=store.bucket, Prefix=first.artifact_key)["Versions"]) == 1


@pytest.mark.django_db
def test_worker_restart_finishes_stored_result_after_version_read_interruption(
    minio_store, settings, monkeypatch
):
    from django.utils import timezone

    store = minio_store
    job = _job()
    staging = store.output_key(job.tenant_id, job.operation_id)
    original, descriptor = _output(1)
    store.client.put_object(Bucket=store.bucket, Key=staging, Body=original, ContentType=ARROW_IPC_CONTENT_TYPE)
    get_object = store.client.get_object

    def temporarily_unavailable(**params):
        if "VersionId" in params:
            raise EndpointConnectionError(endpoint_url="http://127.0.0.1")
        return get_object(**params)

    monkeypatch.setattr(store.client, "get_object", temporarily_unavailable)
    provenance = []
    monkeypatch.setattr(tasks, "_post_provenance", lambda job, **kwargs: provenance.append(job.pk))
    pending = _complete(job, store, staging, descriptor)
    assert pending == {"status": "pending", "runpod_job_id": "fixture-job"}
    job.refresh_from_db()
    assert job.status == Job.Status.RUNNING
    assert not job.output_artifact_key
    assert job.output_publication and job.output_publication_after
    changed, other = _output(2)
    assert _complete(job, store, staging, other)["status"] == "conflict"
    store.client.put_object(Bucket=store.bucket, Key=staging, Body=changed, ContentType=ARROW_IPC_CONTENT_TYPE)
    assert not provenance

    # A new worker and S3 client recover the accepted candidate with creation disabled.
    settings.ARTIFACT_IMMUTABLE_OFFLOAD_RESULTS = False
    Job.objects.filter(pk=job.pk).update(output_publication_after=timezone.now())
    assert tasks.sweep_offload_publications() == 1
    assert tasks.sweep_offload_publications() == 0
    job.refresh_from_db()
    assert job.output_payload_digest == descriptor["payload_digest"]
    assert job.output_publication is None and job.output_publication_after is None
    assert httpx.get(_download(job).json()["output"]["download_url"]).content == original
    assert provenance == [job.pk]


@pytest.mark.django_db
def test_unversioned_result_cannot_be_accepted(minio_store):
    store = minio_store
    store.client.put_bucket_versioning(Bucket=store.bucket, VersioningConfiguration={"Status": "Suspended"})
    job = _job()
    staging = store.output_key(job.tenant_id, job.operation_id)
    payload, descriptor = _output(7)
    store.client.put_object(Bucket=store.bucket, Key=staging, Body=payload, ContentType=ARROW_IPC_CONTENT_TYPE)
    assert _complete(job, store, staging, descriptor)["status"] == "failed"
    job.refresh_from_db()
    assert not job.output_artifact_key
    assert not job.output_artifact_version_id


@pytest.mark.django_db(transaction=True)
def test_cancel_during_object_publication_wins_the_job_decision(minio_store, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from django.db import connection, connections

    if connection.vendor != "postgresql":
        pytest.skip("requires two independent PostgreSQL Job transactions")

    job = _job()
    store = minio_store
    staging = store.output_key(job.tenant_id, job.operation_id)
    payload, descriptor = _output(1)
    store.client.put_object(Bucket=store.bucket, Key=staging, Body=payload, ContentType=ARROW_IPC_CONTENT_TYPE)
    reached_storage = Event()
    release_storage = Event()
    original_put = store.client.put_object

    def hold_sealed_create(**params):
        reached_storage.set()
        assert release_storage.wait(15)
        return original_put(**params)

    monkeypatch.setattr(store.client, "put_object", hold_sealed_create)
    cleanup = []
    monkeypatch.setattr(tasks.cancel_job_task, "delay", lambda job_id: cleanup.append(job_id))
    provenance = []
    monkeypatch.setattr(tasks, "_post_provenance", lambda record, **kwargs: provenance.append(record.pk))

    def publish():
        try:
            return _complete(Job.objects.get(pk=job.pk), store, staging, descriptor)
        finally:
            connections.close_all()

    key = mint_api_key(job.tenant, scopes=["offload:cancel"])
    with ThreadPoolExecutor(max_workers=1) as pool:
        completion = pool.submit(publish)
        try:
            assert reached_storage.wait(15)
            job.refresh_from_db()
            assert job.output_publication_after is not None
            cancellation = Client().post(
                f"/internal/offload/{job.id}/cancel", HTTP_AUTHORIZATION=f"Bearer {key.plaintext}"
            )
            assert cancellation.status_code == 200
            assert cancellation.json()["canceled"]
        finally:
            release_storage.set()
        assert completion.result(timeout=15)["status"] == Job.Status.CANCELED

    job.refresh_from_db()
    assert cleanup == [str(job.id)] and not provenance
    assert job.status == Job.Status.CANCELED
    assert job.output_publication is None and job.output_publication_after is None
    assert not job.output_artifact_key and not job.output_artifact_version_id
    assert tasks.sweep_offload_publications() == 0
