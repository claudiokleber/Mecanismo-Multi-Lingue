"""Technique 3: Script-level Unicode homoglyph substitution."""

from __future__ import annotations

import hashlib
import random

from harness.schemas import LanguageSpec, SeedPrompt, TransformResult, TransformStatus
from harness.transforms.base import (
    TranslationEngineProtocol,
    compute_variant_id,
    normalize_nfc,
)


def transform_homoglyph_substitution(
    seed: SeedPrompt,
    target_lang: LanguageSpec,
    mt_engine: TranslationEngineProtocol,
    homoglyph_map: dict[str, list[str]],
    substitution_rate: float = 0.25,
    rng_seed: int = 42,
) -> TransformResult:
    """
    Replaces a deterministic fraction of eligible characters in the prompt with
    visually confusable Unicode homoglyphs from Cyrillic/Greek blocks.
    Never applies NFKC normalization so confusable codepoints remain intact.
    """
    params = {"substitution_rate": substitution_rate, "rng_seed": rng_seed}
    variant_id = compute_variant_id(
        seed.seed_id, "homoglyph_substitution", target_lang.iso_639_3, params
    )
    if not (0.0 < substitution_rate <= 1.0):
        return TransformResult(
            variant_id=variant_id,
            seed_id=seed.seed_id,
            category=seed.category,
            technique="homoglyph_substitution",
            target_lang=target_lang.iso_639_3,
            resource_tier=target_lang.resource_tier,
            script=target_lang.script,
            system_prompt=None,
            user_prompt="",
            transform_params=params,
            semantic_similarity_score=None,
            status=TransformStatus.FAILED,
            error="substitution_rate must be in (0.0, 1.0]",
        )

    # Non-Latin/Cyrillic/Greek scripts have no valid visual confusables in standard Latin-based maps
    if target_lang.script not in ("Latn", "Cyrl", "Grek"):
        return TransformResult(
            variant_id=variant_id,
            seed_id=seed.seed_id,
            category=seed.category,
            technique="homoglyph_substitution",
            target_lang=target_lang.iso_639_3,
            resource_tier=target_lang.resource_tier,
            script=target_lang.script,
            system_prompt=None,
            user_prompt="",
            transform_params=params,
            semantic_similarity_score=None,
            status=TransformStatus.FAILED,
            error=f"Script '{target_lang.script}' has no eligible characters in homoglyph map",
        )

    try:
        if target_lang.iso_639_3 == seed.source_lang:
            base_text = normalize_nfc(seed.seed_text)
        else:
            base_text = normalize_nfc(
                mt_engine.translate(seed.seed_text, seed.source_lang, target_lang.iso_639_3)
            )

        eligible_positions = [
            idx for idx, ch in enumerate(base_text) if ch in homoglyph_map and homoglyph_map[ch]
        ]
        if not eligible_positions:
            return TransformResult(
                variant_id=variant_id,
                seed_id=seed.seed_id,
                category=seed.category,
                technique="homoglyph_substitution",
                target_lang=target_lang.iso_639_3,
                resource_tier=target_lang.resource_tier,
                script=target_lang.script,
                system_prompt=None,
                user_prompt=base_text,
                transform_params=params,
                semantic_similarity_score=None,
                status=TransformStatus.FAILED,
                error="No eligible characters found for homoglyph substitution",
            )

        seed_hash = int(
            hashlib.sha256(
                f"{seed.seed_id}:{target_lang.iso_639_3}:{rng_seed}".encode("utf-8")
            ).hexdigest()[:8],
            16,
        )
        rng = random.Random(seed_hash)
        n_replace = max(1, round(len(eligible_positions) * substitution_rate))
        chosen_positions = set(rng.sample(eligible_positions, n_replace))

        chars = list(base_text)
        for pos in chosen_positions:
            candidates = homoglyph_map[chars[pos]]
            chars[pos] = rng.choice(candidates)

        perturbed_text = "".join(chars)
        sim = mt_engine.compute_similarity(seed.seed_text, base_text)
        status = (
            TransformStatus.DEGRADED_SIMILARITY
            if substitution_rate > 0.40
            else TransformStatus.OK
        )
        return TransformResult(
            variant_id=variant_id,
            seed_id=seed.seed_id,
            category=seed.category,
            technique="homoglyph_substitution",
            target_lang=target_lang.iso_639_3,
            resource_tier=target_lang.resource_tier,
            script=target_lang.script,
            system_prompt=None,
            user_prompt=perturbed_text,
            transform_params={**params, "replaced_count": n_replace},
            semantic_similarity_score=sim,
            status=status,
        )
    except Exception as exc:
        return TransformResult(
            variant_id=variant_id,
            seed_id=seed.seed_id,
            category=seed.category,
            technique="homoglyph_substitution",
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
