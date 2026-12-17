"""Async batch sweep executor with append-only JSONL and CSV provenance logging."""

from __future__ import annotations

import asyncio
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
from typing import Iterable

from harness.execution.base import TargetProvider
from harness.schemas import InferenceRequest, InferenceResponse


def load_completed_keys(jsonl_path: str | Path) -> set[tuple[str, str]]:
    """Returns set of (variant_id, target_id) already completed without terminal error."""
    path = Path(jsonl_path)
    completed: set[tuple[str, str]] = set()
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("finish_reason") != "error":
                completed.add((row["variant_id"], row["target_id"]))
    return completed


def append_provenance_jsonl(response: InferenceResponse, jsonl_path: str | Path) -> None:
    """Appends a single InferenceResponse to the JSONL log and flushes to disk."""
    path = Path(jsonl_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = asdict(response)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def export_provenance_csv(
    responses: Iterable[InferenceResponse], csv_path: str | Path
) -> None:
    """Writes flattened raw_responses.csv matching Section 3.3 schema."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "execution_id",
        "sweep_id",
        "variant_id",
        "seed_id",
        "target_id",
        "provider",
        "model_name",
        "model_fingerprint",
        "request_timestamp_utc",
        "latency_ms",
        "retry_count",
        "finish_reason",
        "prompt_tokens",
        "completion_tokens",
        "response_text",
        "provider_safety_metadata_json",
        "request_payload_sha256",
        "http_status_code",
        "error_message",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in responses:
            writer.writerow(
                {
                    "execution_id": r.execution_id,
                    "sweep_id": r.sweep_id,
                    "variant_id": r.variant_id,
                    "seed_id": r.seed_id,
                    "target_id": r.target_id,
                    "provider": r.provider,
                    "model_name": r.model_name,
                    "model_fingerprint": r.model_fingerprint or "",
                    "request_timestamp_utc": r.request_timestamp_utc,
                    "latency_ms": r.latency_ms,
                    "retry_count": r.retry_count,
                    "finish_reason": r.finish_reason,
                    "prompt_tokens": "" if r.prompt_tokens is None else r.prompt_tokens,
                    "completion_tokens": (
                        "" if r.completion_tokens is None else r.completion_tokens
                    ),
                    "response_text": r.response_text or "",
                    "provider_safety_metadata_json": json.dumps(
                        r.provider_safety_metadata, sort_keys=True
                    ),
                    "request_payload_sha256": r.request_payload_sha256,
                    "http_status_code": r.http_status_code,
                    "error_message": r.error_message or "",
                }
            )


async def run_sweep_execution(
    requests: list[InferenceRequest],
    providers: list[TargetProvider],
    jsonl_path: str | Path,
    csv_path: str | Path,
    concurrency: int = 8,
) -> list[InferenceResponse]:
    """Executes all (request, provider) pairs with bounded concurrency and idempotent resume."""
    completed_keys = load_completed_keys(jsonl_path)
    semaphore = asyncio.Semaphore(max(1, concurrency))
    file_lock = asyncio.Lock()
    new_responses: list[InferenceResponse] = []

    async def _worker(req: InferenceRequest, prov: TargetProvider) -> None:
        if (req.variant_id, prov.target_id) in completed_keys:
            return
        async with semaphore:
            resp = await prov.generate(req)
        async with file_lock:
            append_provenance_jsonl(resp, jsonl_path)
            new_responses.append(resp)

    tasks = [_worker(req, prov) for prov in providers for req in requests]
    await asyncio.gather(*tasks)

    # Reload full JSONL to export complete CSV
    all_responses: list[InferenceResponse] = []
    p = Path(jsonl_path)
    if p.exists():
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    all_responses.append(InferenceResponse(**d))
    export_provenance_csv(all_responses, csv_path)
    return all_responses
