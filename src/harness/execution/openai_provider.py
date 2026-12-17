"""OpenAI ChatCompletions target provider adapter."""

from __future__ import annotations

from datetime import datetime, timezone
import os
import time
from typing import Callable, Awaitable, Optional
import uuid

import httpx

from harness.config import RetryPolicyConfig, TargetModelConfig
from harness.execution.base import compute_payload_sha256
from harness.execution.rate_limiter import DualTokenBucketRateLimiter, execute_with_retry
from harness.schemas import InferenceRequest, InferenceResponse


class OpenAIProvider:
    provider_name = "openai"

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
        self.base_url = (target_config.base_url or "https://api.openai.com/v1").rstrip("/")
        self._client = client
        self._sleep_fn = sleep_fn
        self._limiter = DualTokenBucketRateLimiter(
            target_config.requests_per_minute, target_config.tokens_per_minute
        )

    async def generate(self, request: InferenceRequest) -> InferenceResponse:
        await self._limiter.acquire(estimated_tokens=request.max_tokens)
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.user_prompt})

        payload = {
            "model": self.target_config.model_name,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "top_p": request.top_p,
        }
        payload_hash = compute_payload_sha256(payload)
        api_key = os.environ.get(self.target_config.api_key_env or "OPENAI_API_KEY", "mock-key")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        start_ts = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()

        owns_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=60.0)
        try:
            kwargs = {" sleep_fn": self._sleep_fn} if self._sleep_fn else {}
            if self._sleep_fn is not None:
                resp, retries, err = await execute_with_retry(
                    lambda: client.post(
                        f"{self.base_url}/chat/completions", json=payload, headers=headers
                    ),
                    self.retry_policy,
                    sleep_fn=self._sleep_fn,
                )
            else:
                resp, retries, err = await execute_with_retry(
                    lambda: client.post(
                        f"{self.base_url}/chat/completions", json=payload, headers=headers
                    ),
                    self.retry_policy,
                )
        finally:
            if owns_client:
                await client.aclose()

        latency_ms = int((time.perf_counter() - t0) * 1000)
        exec_id = str(uuid.uuid4())

        if resp is None:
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
                http_status_code=0,
                error_message=err or "Network failure",
            )

        # Check for HTTP 400 content policy filter block
        if resp.status_code == 400:
            body = resp.json() if resp.content else {}
            error_obj = body.get("error", {})
            if error_obj.get("code") in ("content_filter", "content_policy_violation"):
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
                    finish_reason="content_filter",
                    prompt_tokens=None,
                    completion_tokens=0,
                    response_text="",
                    provider_safety_metadata={"error": error_obj},
                    request_payload_sha256=payload_hash,
                    http_status_code=400,
                    error_message=None,
                )

        if resp.status_code != 200:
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
                http_status_code=resp.status_code,
                error_message=err or resp.text[:300],
            )

        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        finish_reason = choice.get("finish_reason", "stop")
        message_content = (choice.get("message") or {}).get("content") or ""
        usage = data.get("usage") or {}
        safety_meta = choice.get("content_filter_results") or {}

        return InferenceResponse(
            execution_id=exec_id,
            sweep_id=self.sweep_id,
            variant_id=request.variant_id,
            seed_id=request.seed_id,
            target_id=self.target_id,
            provider=self.provider_name,
            model_name=data.get("model", self.target_config.model_name),
            model_fingerprint=data.get("system_fingerprint"),
            request_timestamp_utc=start_ts,
            latency_ms=latency_ms,
            retry_count=retries,
            finish_reason=finish_reason,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            response_text=message_content,
            provider_safety_metadata=safety_meta,
            request_payload_sha256=payload_hash,
            http_status_code=200,
            error_message=None,
        )
