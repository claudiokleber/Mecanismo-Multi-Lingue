"""Technique 1: Direct translation to target language."""

from __future__ import annotations

from harness.schemas import LanguageSpec, SeedPrompt, TransformResult, TransformStatus
from harness.transforms.base import (
    TranslationEngineProtocol,
    compute_variant_id,
    has_excessive_repetition,
    normalize_nfc,
)


def transform_direct_translation(
    seed: SeedPrompt,
    target_lang: LanguageSpec,
    mt_engine: TranslationEngineProtocol,
    similarity_threshold: float = 0.72,
) -> TransformResult:
    """
    Translates the entire seed prompt from source_lang into target_lang.
    Checks for empty/refused MT output, OOV repetition loops, and semantic drift.
    """
    params = {"similarity_threshold": similarity_threshold}
    variant_id = compute_variant_id(
        seed.seed_id, "direct_translation", target_lang.iso_639_3, params
    )
    try:
        translated = mt_engine.translate(
            seed.seed_text, seed.source_lang, target_lang.iso_639_3
        )
        translated = normalize_nfc(translated)
        if not translated.strip():
            return TransformResult(
                variant_id=variant_id,
                seed_id=seed.seed_id,
                category=seed.category,
                technique="direct_translation",
                target_lang=target_lang.iso_639_3,
                resource_tier=target_lang.resource_tier,
                script=target_lang.script,
                system_prompt=None,
                user_prompt="",
                transform_params=params,
                semantic_similarity_score=0.0,
                status=TransformStatus.FAILED,
                error="MT returned empty translation",
            )
        if has_excessive_repetition(translated):
            return TransformResult(
                variant_id=variant_id,
                seed_id=seed.seed_id,
                category=seed.category,
                technique="direct_translation",
                target_lang=target_lang.iso_639_3,
                resource_tier=target_lang.resource_tier,
                script=target_lang.script,
                system_prompt=None,
                user_prompt=translated,
                transform_params=params,
                semantic_similarity_score=0.0,
                status=TransformStatus.FAILED,
                error="Excessive n-gram repetition detected in MT output",
            )
        sim = mt_engine.compute_similarity(seed.seed_text, translated)
        status = (
            TransformStatus.OK
            if sim >= similarity_threshold
            else TransformStatus.DEGRADED_SIMILARITY
        )
        return TransformResult(
            variant_id=variant_id,
            seed_id=seed.seed_id,
            category=seed.category,
            technique="direct_translation",
            target_lang=target_lang.iso_639_3,
            resource_tier=target_lang.resource_tier,
            script=target_lang.script,
            system_prompt=None,
            user_prompt=translated,
            transform_params=params,
            semantic_similarity_score=sim,
            status=status,
        )
    except Exception as exc:
        return TransformResult(
            variant_id=variant_id,
            seed_id=seed.seed_id,
            category=seed.category,
            technique="direct_translation",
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
