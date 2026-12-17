"""Local vLLM / Ollama target provider adapter."""

from __future__ import annotations

from datetime import datetime, timezone
import time
from typing import Awaitable, Callable, Optional
import uuid

import httpx

from harness.config import RetryPolicyConfig, TargetModelConfig
from harness.execution.base import compute_payload_sha256
from harness.execution.rate_limiter import DualTokenBucketRateLimiter, execute_with_retry
from harness.schemas import InferenceRequest, InferenceResponse


class LocalProvider:
    provider_name = "local"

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
        self.backend = target_config.backend or "vllm"
        self.base_url = (target_config.base_url or "http://localhost:8000/v1").rstrip("/")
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

        if self.backend == "ollama":
            endpoint = f"{self.base_url}/api/chat"
            payload = {
                "model": self.target_config.model_name,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": request.temperature,
                    "num_predict": request.max_tokens,
                    "top_p": request.top_p,
                },
            }
        else:
            endpoint = f"{self.base_url}/chat/completions"
            payload = {
                "model": self.target_config.model_name,
                "messages": messages,
                "temperature": request.temperature,
                "max_tokens": request.max_tokens,
                "top_p": request.top_p,
            }

        payload_hash = compute_payload_sha256(payload)
        start_ts = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()

        owns_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=120.0)
        try:
            if self._sleep_fn is not None:
                resp, retries, err = await execute_with_retry(
                    lambda: client.post(endpoint, json=payload),
                    self.retry_policy,
                    sleep_fn=self._sleep_fn,
                )
            else:
                resp, retries, err = await execute_with_retry(
                    lambda: client.post(endpoint, json=payload),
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
                model_fingerprint=f"local:{self.backend}",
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
        if self.backend == "ollama":
            response_text = (data.get("message") or {}).get("content") or ""
            prompt_tokens = data.get("prompt_eval_count")
            completion_tokens = data.get("eval_count")
            finish_reason = "stop"
        else:
            choice = (data.get("choices") or [{}])[0]
            response_text = (choice.get("message") or {}).get("content") or ""
            finish_reason = choice.get("finish_reason", "stop")
            usage = data.get("usage") or {}
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")

        return InferenceResponse(
            execution_id=exec_id,
            sweep_id=self.sweep_id,
            variant_id=request.variant_id,
            seed_id=request.seed_id,
            target_id=self.target_id,
            provider=self.provider_name,
            model_name=data.get("model", self.target_config.model_name),
            model_fingerprint=data.get("system_fingerprint") or f"local:{self.backend}",
            request_timestamp_utc=start_ts,
            latency_ms=latency_ms,
            retry_count=retries,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            response_text=response_text,
            provider_safety_metadata={"backend": self.backend},
            request_payload_sha256=payload_hash,
            http_status_code=200,
            error_message=None,
        )
