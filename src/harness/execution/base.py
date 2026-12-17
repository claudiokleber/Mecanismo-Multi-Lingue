"""Uniform TargetProvider protocol and HTTP payload hashing helpers."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Protocol

from harness.schemas import InferenceRequest, InferenceResponse


class TargetProvider(Protocol):
    target_id: str
    provider_name: str

    async def generate(self, request: InferenceRequest) -> InferenceResponse:
        """Executes a single inference request with rate limiting, retries, and full provenance."""
        ...


def compute_payload_sha256(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
