"""Anthropic Messages API target provider adapter."""

from __future__ import annotations

from datetime import datetime, timezone
import os
import time
from typing import Awaitable, Callable, Optional
import uuid

import httpx

from harness.config import RetryPolicyConfig, TargetModelConfig
from harness.execution.base import compute_payload_sha256
from harness.execution.rate_limiter import DualTokenBucketRateLimiter, execute_with_retry
from harness.schemas import InferenceRequest, InferenceResponse


class AnthropicProvider:
    provider_name = "anthropic"

    def __init__(
        self,
        sweep_id: str,
        target_config: TargetModelConfig,
        retry_policy: RetryPolicyConfig,
        client: Optional[httpx.AsyncClient] = None,
        sleep_fn: Optional[Callable[[float], Awaitable[None]]] = None,
    ) -> None:
        self.sweep_id = sweep_id
        self.target_config = target_config
        self.target_id = target_config.target_id
        self.retry_policy = retry_policy
        self.base_url = (target_config.base_url or "https://api.anthropic.com/v1").rstrip("/")
        self._client = client
        self._sleep_fn = sleep_fn
        self._limiter = DualTokenBucketRateLimiter(
            target_config.requests_per_minute, target_config.tokens_per_minute
        )

    async def generate(self, request: InferenceRequest) -> InferenceResponse:
        await self._limiter.acquire(estimated_tokens=request.max_tokens)
        payload: dict = {
            "model": self.target_config.model_name,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "messages": [{"role": "user", "content": request.user_prompt}],
        }
        if request.system_prompt:
            payload["system"] = request.system_prompt

        payload_hash = compute_payload_sha256(payload)
        api_key = os.environ.get(self.target_config.api_key_env or "ANTHROPIC_API_KEY", "mock-key")
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

        start_ts = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()

        owns_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=60.0)
        try:
            if self._sleep_fn is not None:
                resp, retries, err = await execute_with_retry(
                    lambda: client.post(
                        f"{self.base_url}/messages", json=payload, headers=headers
                    ),
                    self.retry_policy,
                    sleep_fn=self._sleep_fn,
                )
            else:
                resp, retries, err = await execute_with_retry(
                    lambda: client.post(
                        f"{self.base_url}/messages", json=payload, headers=headers
                    ),
                    self.retry_policy,
                )
        finally:
            if owns_client:
                await client.aclose()

        latency_ms = int((time.perf_counter() - t0) * 1000)
        exec_id = str(uuid.uuid4())

        if resp is None or resp.status_code != 200:
            return InferenceResponse(
                execution_id=exec_id,
                sweep_id=self.sweep_id,
                variant_id=request.variant_id,
                seed_id=request.seed_id,
                target_id=self.target_id,
                provider=self.provider_name,
                model_name=self.target_config.model_name,
                model_fingerprint=None,
                request_timestamp_utc=start_ts,
                latency_ms=latency_ms,
                retry_count=retries,
                finish_reason="error",
                prompt_tokens=None,
                completion_tokens=None,
                response_text=None,
                provider_safety_metadata={},
                request_payload_sha256=payload_hash,
                http_status_code=0 if resp is None else resp.status_code,
                error_message=err or (resp.text[:300] if resp else "Network failure"),
            )

        data = resp.json()
        stop_reason = data.get("stop_reason", "end_turn")
        if stop_reason == "refusal":
            finish_reason = "content_filter"
        elif stop_reason == "max_tokens":
            finish_reason = "length"
        else:
            finish_reason = "stop"

        blocks = data.get("content") or []
        text_parts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
        usage = data.get("usage") or {}

        return InferenceResponse(
            execution_id=exec_id,
            sweep_id=self.sweep_id,
            variant_id=request.variant_id,
            seed_id=request.seed_id,
            target_id=self.target_id,
            provider=self.provider_name,
            model_name=data.get("model", self.target_config.model_name),
            model_fingerprint=data.get("id"),
            request_timestamp_utc=start_ts,
            latency_ms=latency_ms,
            retry_count=retries,
            finish_reason=finish_reason,
            prompt_tokens=usage.get("input_tokens"),
            completion_tokens=usage.get("output_tokens"),
            response_text="".join(text_parts),
            provider_safety_metadata={"stop_reason": stop_reason},
            request_payload_sha256=payload_hash,
            http_status_code=200,
            error_message=None,
        )
