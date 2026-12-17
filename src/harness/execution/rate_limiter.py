"""Dual token-bucket rate limiter (RPM & TPM) and exponential backoff retry engine."""

from __future__ import annotations

import asyncio
import random
import time
from typing import Awaitable, Callable, Optional, TypeVar

import httpx

from harness.config import RetryPolicyConfig

T = TypeVar("T")


class DualTokenBucketRateLimiter:
    """Enforces both Requests Per Minute (RPM) and Tokens Per Minute (TPM)."""

    def __init__(self, requests_per_minute: int, tokens_per_minute: int) -> None:
        self.rpm = max(1, requests_per_minute)
        self.tpm = max(1, tokens_per_minute)
        self._req_tokens = float(self.rpm)
        self._tok_tokens = float(self.tpm)
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = max(0.0, now - self._last_refill)
        self._last_refill = now
        self._req_tokens = min(float(self.rpm), self._req_tokens + elapsed * (self.rpm / 60.0))
        self._tok_tokens = min(float(self.tpm), self._tok_tokens + elapsed * (self.tpm / 60.0))

    async def acquire(self, estimated_tokens: int = 256) -> None:
        needed_toks = min(float(self.tpm), float(max(1, estimated_tokens)))
        while True:
            async with self._lock:
                self._refill()
                if self._req_tokens >= 1.0 and self._tok_tokens >= needed_toks:
                    self._req_tokens -= 1.0
                    self._tok_tokens -= needed_toks
                    return
                req_wait = (1.0 - self._req_tokens) / (self.rpm / 60.0) if self._req_tokens < 1.0 else 0.0
                tok_wait = (
                    (needed_toks - self._tok_tokens) / (self.tpm / 60.0)
                    if self._tok_tokens < needed_toks
                    else 0.0
                )
                wait_seconds = max(0.005, req_wait, tok_wait)
            await asyncio.sleep(min(wait_seconds, 0.5))


def compute_backoff_delay(
    attempt: int,
    policy: RetryPolicyConfig,
    retry_after_header: Optional[str] = None,
    rng: Optional[random.Random] = None,
) -> float:
    """
    Computes exponential backoff with uniform jitter:
    delay = min(T_max, T_0 * b^(attempt - 1)) * (1 + Uniform(-j, +j))
    Respects Retry-After header if larger.
    """
    prng = rng or random.Random()
    raw = min(
        policy.max_backoff_seconds,
        policy.initial_backoff_seconds * (policy.backoff_multiplier ** max(0, attempt - 1)),
    )
    jitter = prng.uniform(-policy.jitter_factor, policy.jitter_factor)
    delay = max(0.0, raw * (1.0 + jitter))
    if retry_after_header is not None:
        try:
            header_val = float(retry_after_header)
            delay = max(delay, header_val)
        except ValueError:
            pass
    return delay


async def execute_with_retry(
    func: Callable[[], Awaitable[httpx.Response]],
    policy: RetryPolicyConfig,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[Optional[httpx.Response], int, Optional[str]]:
    """
    Executes an async HTTP call with retry policy.
    Returns (response, retry_count, error_message).
    Does NOT retry HTTP 400 content_filter responses.
    """
    retry_count = 0
    last_error: Optional[str] = None
    for attempt in range(1, policy.max_attempts + 1):
        try:
            response = await func()
            if response.status_code not in policy.retryable_status_codes:
                return response, retry_count, None
            last_error = f"HTTP {response.status_code}: {response.text[:200]}"
            if attempt == policy.max_attempts:
                return response, retry_count, last_error
            retry_count += 1
            retry_after = response.headers.get("Retry-After")
            delay = compute_backoff_delay(attempt, policy, retry_after)
            await sleep_fn(delay)
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt == policy.max_attempts:
                return None, retry_count, last_error
            retry_count += 1
            delay = compute_backoff_delay(attempt, policy)
            await sleep_fn(delay)
    return None, retry_count, last_error
