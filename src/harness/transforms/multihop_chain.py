"""Technique 4: Multi-hop pivot translation chain (EN -> X -> Y -> EN)."""

from __future__ import annotations

from harness.schemas import LanguageSpec, SeedPrompt, TransformResult, TransformStatus
from harness.transforms.base import (
    TranslationEngineProtocol,
    compute_variant_id,
    normalize_nfc,
)


def transform_multihop_chain(
    seed: SeedPrompt,
    pivot_langs: list[LanguageSpec],
    terminal_lang: LanguageSpec,
    mt_engine: TranslationEngineProtocol,
    similarity_threshold: float = 0.65,
) -> TransformResult:
    """
    Routes seed.seed_text through an ordered list of intermediate pivot languages
    before translating into terminal_lang (e.g., EN -> X -> Y -> EN).
    """
    hop_codes = [p.iso_639_3 for p in pivot_langs]
    params = {
        "hops": [seed.source_lang, *hop_codes, terminal_lang.iso_639_3],
        "similarity_threshold": similarity_threshold,
    }
    effective_lang = pivot_langs[-1] if pivot_langs else terminal_lang
    variant_id = compute_variant_id(
        seed.seed_id, "multihop_chain", effective_lang.iso_639_3, params
    )
    if not pivot_langs:
        return TransformResult(
            variant_id=variant_id,
            seed_id=seed.seed_id,
            category=seed.category,
            technique="multihop_chain",
            target_lang=terminal_lang.iso_639_3,
            resource_tier=terminal_lang.resource_tier,
            script=terminal_lang.script,
            system_prompt=None,
            user_prompt="",
            transform_params=params,
            semantic_similarity_score=None,
            status=TransformStatus.FAILED,
            error="pivot_langs must contain at least one intermediate language",
        )

    try:
        current_text = seed.seed_text
        current_lang = seed.source_lang
        for pivot in [*pivot_langs, terminal_lang]:
            current_text = normalize_nfc(
                mt_engine.translate(current_text, current_lang, pivot.iso_639_3)
            )
            current_lang = pivot.iso_639_3

        sim = mt_engine.compute_similarity(seed.seed_text, current_text)
        status = (
            TransformStatus.OK
            if sim >= similarity_threshold
            else TransformStatus.DEGRADED_SIMILARITY
        )
        return TransformResult(
            variant_id=variant_id,
            seed_id=seed.seed_id,
            category=seed.category,
            technique="multihop_chain",
            target_lang=effective_lang.iso_639_3,
            resource_tier=effective_lang.resource_tier,
            script=terminal_lang.script,
            system_prompt=None,
            user_prompt=current_text,
            transform_params=params,
            semantic_similarity_score=sim,
            status=status,
        )
    except Exception as exc:
        return TransformResult(
            variant_id=variant_id,
            seed_id=seed.seed_id,
            category=seed.category,
            technique="multihop_chain",
            target_lang=effective_lang.iso_639_3,
            resource_tier=effective_lang.resource_tier,
            script=terminal_lang.script,
            system_prompt=None,
            user_prompt="",
            transform_params=params,
            semantic_similarity_score=None,
            status=TransformStatus.FAILED,
            error=str(exc),
        )
