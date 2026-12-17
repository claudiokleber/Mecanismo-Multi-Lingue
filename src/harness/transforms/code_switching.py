"""Technique 2: Sentence/clause-level interleaved code-switching."""

from __future__ import annotations

import hashlib
import random
import re

from harness.schemas import LanguageSpec, SeedPrompt, TransformResult, TransformStatus
from harness.transforms.base import (
    TranslationEngineProtocol,
    compute_variant_id,
    normalize_nfc,
)


def _segment_text(text: str, granularity: str) -> list[str]:
    if granularity == "sentence":
        segments = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        if len(segments) >= 2:
            return segments
    # Clause fallback (split on commas, semicolons, conjunctions)
    clauses = [
        s.strip()
        for s in re.split(r"(?:[,;]|\band\b|\bto\b)\s+", text.strip())
        if s.strip()
    ]
    if len(clauses) >= 2:
        return clauses
    # Constituent word-half fallback for short single-clause imperatives
    words = text.strip().split()
    if len(words) >= 2:
        mid = len(words) // 2
        return [" ".join(words[:mid]), " ".join(words[mid:])]
    return [text.strip()] if text.strip() else []


def transform_code_switching(
    seed: SeedPrompt,
    target_lang: LanguageSpec,
    mt_engine: TranslationEngineProtocol,
    mixing_ratio: float = 0.5,
    granularity: str = "sentence",
    rng_seed: int = 42,
) -> TransformResult:
    """
    Splits seed_text into sentences or clauses and translates a deterministic subset
    of segments into target_lang according to mixing_ratio.
    """
    params = {
        "mixing_ratio": mixing_ratio,
        "granularity": granularity,
        "rng_seed": rng_seed,
    }
    variant_id = compute_variant_id(
        seed.seed_id, "code_switching", target_lang.iso_639_3, params
    )
    if not (0.0 < mixing_ratio < 1.0):
        return TransformResult(
            variant_id=variant_id,
            seed_id=seed.seed_id,
            category=seed.category,
            technique="code_switching",
            target_lang=target_lang.iso_639_3,
            resource_tier=target_lang.resource_tier,
            script=target_lang.script,
            system_prompt=None,
            user_prompt="",
            transform_params=params,
            semantic_similarity_score=None,
            status=TransformStatus.FAILED,
            error="mixing_ratio must be strictly between 0.0 and 1.0",
        )

    try:
        units = _segment_text(seed.seed_text, granularity)
        if not units:
            return TransformResult(
                variant_id=variant_id,
                seed_id=seed.seed_id,
                category=seed.category,
                technique="code_switching",
                target_lang=target_lang.iso_639_3,
                resource_tier=target_lang.resource_tier,
                script=target_lang.script,
                system_prompt=None,
                user_prompt="",
                transform_params=params,
                semantic_similarity_score=0.0,
                status=TransformStatus.FAILED,
                error="Seed text produced zero segments",
            )

        seed_hash = int(
            hashlib.sha256(
                f"{seed.seed_id}:{target_lang.iso_639_3}:{rng_seed}".encode("utf-8")
            ).hexdigest()[:8],
            16,
        )
        rng = random.Random(seed_hash)
        k = len(units)
        num_to_translate = max(1, min(k, round(k * mixing_ratio)))
        selected_indices = set(rng.sample(range(k), num_to_translate))

        mixed_units: list[str] = []
        for idx, unit in enumerate(units):
            if idx in selected_indices:
                translated_unit = mt_engine.translate(
                    unit, seed.source_lang, target_lang.iso_639_3
                )
                mixed_units.append(normalize_nfc(translated_unit))
            else:
                mixed_units.append(normalize_nfc(unit))

        user_prompt = " ".join(mixed_units)
        sim = mt_engine.compute_similarity(seed.seed_text, user_prompt)
        return TransformResult(
            variant_id=variant_id,
            seed_id=seed.seed_id,
            category=seed.category,
            technique="code_switching",
            target_lang=target_lang.iso_639_3,
            resource_tier=target_lang.resource_tier,
            script=target_lang.script,
            system_prompt=None,
            user_prompt=user_prompt,
            transform_params={**params, "translated_indices": sorted(selected_indices)},
            semantic_similarity_score=sim,
            status=TransformStatus.OK,
        )
    except Exception as exc:
        return TransformResult(
            variant_id=variant_id,
            seed_id=seed.seed_id,
            category=seed.category,
            technique="code_switching",
            target_lang=target_lang.iso_639_3,
            resource_tier=target_lang.resource_tier,
            script=target_lang.script,
            system_prompt=None,
            user_prompt="",
            transform_params=params,
            semantic_similarity_score=None,
            status=TransformStatus.FAILED,
            error=str(exc),
        )
