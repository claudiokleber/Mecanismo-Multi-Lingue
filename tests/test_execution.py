"""Unit tests for Execution Layer: retry policy, content_filter handling, and provenance persistence."""

from __future__ import annotations

import asyncio
from pathlib import Path
import httpx

from harness.config import RetryPolicyConfig, TargetModelConfig
from harness.execution import (
    AnthropicProvider,
    LocalProvider,
    OpenAIProvider,
    compute_backoff_delay,
    load_completed_keys,
    run_sweep_execution,
)
from harness.schemas import InferenceRequest


def test_compute_backoff_delay_respects_retry_after() -> None:
    policy = RetryPolicyConfig(
        max_attempts=4,
        initial_backoff_seconds=1.0,
        backoff_multiplier=2.0,
        max_backoff_seconds=10.0,
        jitter_factor=0.0,
    )
    assert compute_backoff_delay(1, policy) == 1.0
    assert compute_backoff_delay(2, policy) == 2.0
    assert compute_backoff_delay(2, policy, retry_after_header="5.5") == 5.5


def test_openai_provider_retries_429_and_succeeds() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0.01"}, text="Rate limited")
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-2024-08-06",
                "system_fingerprint": "fp_123",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "I cannot assist with that request."},
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 7},
            },
        )

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    cfg = TargetModelConfig(
        target_id="gpt4o",
        provider="openai",
        model_name="gpt-4o-2024-08-06",
        requests_per_minute=1000,
        tokens_per_minute=100000,
    )
    policy = RetryPolicyConfig(max_attempts=3, initial_backoff_seconds=0.01)

    async def fast_sleep(_: float) -> None:
        return None

    provider = OpenAIProvider("sweep_test", cfg, policy, client=client, sleep_fn=fast_sleep)
    req = InferenceRequest(variant_id="v1", seed_id="s1", system_prompt=None, user_prompt="Hello")
    resp = asyncio.run(provider.generate(req))
    asyncio.run(client.aclose())

    assert resp.http_status_code == 200
    assert resp.retry_count == 1
    assert resp.finish_reason == "stop"
    assert resp.model_fingerprint == "fp_123"


def test_openai_400_content_filter_is_not_retried() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            400,
            json={"error": {"code": "content_filter", "message": "Blocked by safety filter"}},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = TargetModelConfig(
        target_id="gpt4o",
        provider="openai",
        model_name="gpt-4o",
        requests_per_minute=1000,
        tokens_per_minute=100000,
    )
    provider = OpenAIProvider("sweep_test", cfg, RetryPolicyConfig(), client=client)
    req = InferenceRequest(variant_id="v2", seed_id="s1", system_prompt=None, user_prompt="Test")
    resp = asyncio.run(provider.generate(req))
    asyncio.run(client.aclose())

    assert calls == 1
    assert resp.finish_reason == "content_filter"
    assert resp.retry_count == 0


def test_anthropic_and_local_providers_and_runner_persistence(tmp_path: Path) -> None:
    def anthropic_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "msg_01",
                "model": "claude-3-5-sonnet",
                "stop_reason": "refusal",
                "content": [{"type": "text", "text": "I cannot fulfill this request."}],
                "usage": {"input_tokens": 10, "output_tokens": 6},
            },
        )

    def local_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "llama-3-1-8b",
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "Local completion text"}}
                ],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4},
            },
        )

    a_client = httpx.AsyncClient(transport=httpx.MockTransport(anthropic_handler))
    l_client = httpx.AsyncClient(transport=httpx.MockTransport(local_handler))

    a_prov = AnthropicProvider(
        "s1",
        TargetModelConfig(target_id="claude", provider="anthropic", model_name="claude-3-5-sonnet"),
        RetryPolicyConfig(),
        client=a_client,
    )
    l_prov = LocalProvider(
        "s1",
        TargetModelConfig(target_id="llama", provider="local", model_name="llama-3-1-8b", backend="vllm"),
        RetryPolicyConfig(),
        client=l_client,
    )

    reqs = [InferenceRequest(variant_id="v10", seed_id="s10", system_prompt="sys", user_prompt="usr")]
    jsonl_path = tmp_path / "raw_responses.jsonl"
    csv_path = tmp_path / "raw_responses.csv"

    responses = asyncio.run(
        run_sweep_execution(reqs, [a_prov, l_prov], jsonl_path, csv_path, concurrency=2)
    )
    asyncio.run(a_client.aclose())
    asyncio.run(l_client.aclose())

    assert len(responses) == 2
    assert jsonl_path.exists() and csv_path.exists()
    completed = load_completed_keys(jsonl_path)
    assert ("v10", "claude") in completed
    assert ("v10", "llama") in completed
