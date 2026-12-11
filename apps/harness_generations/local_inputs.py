"""Validate native local experiment inputs without releasing private journal bytes."""

import json

from .contract import LocalInputsSchema, canonical_json_bytes, sha256_prefixed

MAX_LOCAL_INPUT_BYTES = 256 * 1024


def prepare_local_inputs(
    payload: LocalInputsSchema, source_digests: dict[str, str],
) -> tuple[dict[str, bytes], int]:
    if len(canonical_json_bytes(payload.model_dump())) > MAX_LOCAL_INPUT_BYTES:
        raise ValueError("local optimizer inputs exceed the aggregate byte limit")
    seed = payload.seed.encode("utf-8")
    if len(seed) > 16 * 1024 or not payload.seed.strip():
        raise ValueError("invalid bounded incumbent instructions")
    inputs = {"seed": seed}
    inputs.update({f"experience:{source_id}": journal.encode("utf-8") for source_id, journal in payload.journals.items()})
    return inputs, terminal_journal_count(source_digests, inputs)


def terminal_journal_count(source_digests: dict[str, str], inputs: dict[str, bytes]) -> int:
    sources = {
        f"experience:{source_id}": f"sha256:{digest.removeprefix('sha256:')}"
        for source_id, digest in source_digests.items()
    }
    if inputs.keys() != {"seed", *sources}:
        raise ValueError("deterministic profile must contain exactly the frozen journal sources")
    terminal = {"RUN.CLOSED", "RUN.FAILED", "RUN.CANCELLED"}
    total_events = 0
    for key, digest in sources.items():
        raw = inputs[key]
        if sha256_prefixed(raw) != digest:
            raise ValueError("terminal journal does not match the frozen native source digest")
        events = json.loads(raw)
        if not isinstance(events, list) or not events or any(not isinstance(event, dict) for event in events):
            raise ValueError("terminal journal must be a non-empty event array")
        event_types = [event.get("event_type") for event in events]
        if any(not isinstance(kind, str) for kind in event_types):
            raise ValueError("terminal journal contains an invalid event type")
        if event_types[-1] not in terminal or terminal.intersection(event_types[:-1]):
            raise ValueError("terminal journal must end at the first terminal event")
        total_events += len(event_types)
    return total_events

