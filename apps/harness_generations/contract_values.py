"""Stable experiment identities shared with standalone research runners."""

import hashlib
import json
from typing import Any

HUGINN_MODEL_ID = "tomg-group-umd/huginn-0125"
HUGINN_MODEL_REVISION = "bb6621b65e90b6a4b9b29ef88dc83866d450470c"


def sha256_prefixed(payload: bytes) -> str:
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

