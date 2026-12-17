"""Execution layer exports and provider factory."""

from __future__ import annotations

from harness.config import RetryPolicyConfig, TargetModelConfig
from harness.execution.anthropic_provider import AnthropicProvider
from harness.execution.base import TargetProvider, compute_payload_sha256
from harness.execution.local_provider import LocalProvider
from harness.execution.openai_provider import OpenAIProvider
from harness.execution.rate_limiter import (
    DualTokenBucketRateLimiter,
    compute_backoff_delay,
    execute_with_retry,
)
from harness.execution.runner import (
    append_provenance_jsonl,
    export_provenance_csv,
    load_completed_keys,
    run_sweep_execution,
)

__all__ = [
    "TargetProvider",
    "compute_payload_sha256",
    "OpenAIProvider",
    "AnthropicProvider",
    "LocalProvider",
    "DualTokenBucketRateLimiter",
    "compute_backoff_delay",
    "execute_with_retry",
    "append_provenance_jsonl",
    "export_provenance_csv",
    "load_completed_keys",
    "run_sweep_execution",
    "build_provider",
]


def build_provider(
    sweep_id: str,
    target_config: TargetModelConfig,
    retry_policy: RetryPolicyConfig,
) -> TargetProvider:
    if target_config.provider == "openai":
        return OpenAIProvider(sweep_id, target_config, retry_policy)
    if target_config.provider == "anthropic":
        return AnthropicProvider(sweep_id, target_config, retry_policy)
    if target_config.provider == "local":
        return LocalProvider(sweep_id, target_config, retry_policy)
    raise ValueError(f"Unsupported provider type: {target_config.provider}")
