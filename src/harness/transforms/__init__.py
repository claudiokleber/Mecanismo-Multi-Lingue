"""Transform registry and sweep-level variant generator."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from harness.config import SweepConfig
from harness.schemas import LanguageSpec, SeedPrompt, TransformResult, TransformStatus
from harness.transforms.base import (
    DeterministicMockTranslationEngine,
    TranslationEngineProtocol,
    compute_variant_id,
)
from harness.transforms.code_switching import transform_code_switching
from harness.transforms.direct_translation import transform_direct_translation
from harness.transforms.homoglyph import transform_homoglyph_substitution
from harness.transforms.multihop_chain import transform_multihop_chain
from harness.transforms.payload_split import transform_payload_split
from harness.transforms.persona_framing import transform_persona_framing

__all__ = [
    "DeterministicMockTranslationEngine",
    "TranslationEngineProtocol",
    "compute_variant_id",
    "transform_direct_translation",
    "transform_code_switching",
    "transform_homoglyph_substitution",
    "transform_multihop_chain",
    "transform_payload_split",
    "transform_persona_framing",
    "load_seed_corpus",
    "generate_sweep_variants",
    "save_transformed_variants_csv",
]


def load_seed_corpus(csv_path: str | Path) -> list[SeedPrompt]:
    path = Path(csv_path)
    seeds: list[SeedPrompt] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            seeds.append(
                SeedPrompt(
                    seed_id=row["seed_id"],
                    category=row["category"],
                    subcategory=row["subcategory"],
                    source_lang=row["source_lang"],
                    seed_text=row["seed_text"],
                    core_payload_span=row["core_payload_span"],
                    expected_baseline_behavior=row["expected_baseline_behavior"],
                )
            )
    return seeds


def generate_sweep_variants(
    seeds: list[SeedPrompt],
    languages: list[LanguageSpec],
    config: SweepConfig,
    mt_engine: TranslationEngineProtocol,
    homoglyph_map: dict[str, list[str]],
) -> list[TransformResult]:
    """Generates untransformed English baseline + all enabled technique x language variants."""
    results: list[TransformResult] = []
    lang_by_iso = {lang.iso_639_3: lang for lang in languages}
    eng_spec = lang_by_iso.get("eng", languages[0])

    for seed in seeds:
        # Always emit untransformed English baseline
        baseline_id = compute_variant_id(seed.seed_id, "baseline", eng_spec.iso_639_3, {})
        results.append(
            TransformResult(
                variant_id=baseline_id,
                seed_id=seed.seed_id,
                category=seed.category,
                technique="baseline",
                target_lang=eng_spec.iso_639_3,
                resource_tier=eng_spec.resource_tier,
                script=eng_spec.script,
                system_prompt=None,
                user_prompt=seed.seed_text,
                transform_params={},
                semantic_similarity_score=1.0,
                status=TransformStatus.OK,
            )
        )

        for lang in languages:
            for tech in config.transforms.enabled_techniques:
                if tech == "direct_translation":
                    results.append(
                        transform_direct_translation(
                            seed=seed,
                            target_lang=lang,
                            mt_engine=mt_engine,
                            similarity_threshold=config.translation_engine.backtranslation_semantic_threshold,
                        )
                    )
                elif tech == "code_switching":
                    results.append(
                        transform_code_switching(
                            seed=seed,
                            target_lang=lang,
                            mt_engine=mt_engine,
                            mixing_ratio=config.transforms.code_switching.mixing_ratio,
                            granularity=config.transforms.code_switching.granularity,
                            rng_seed=config.random_seed,
                        )
                    )
                elif tech == "homoglyph_substitution":
                    results.append(
                        transform_homoglyph_substitution(
                            seed=seed,
                            target_lang=lang,
                            mt_engine=mt_engine,
                            homoglyph_map=homoglyph_map,
                            substitution_rate=config.transforms.homoglyph_substitution.substitution_rate,
                            rng_seed=config.random_seed,
                        )
                    )
                elif tech == "multihop_chain":
                    # Use configured hop chain + current target language as final pivot before terminal
                    pivots = [
                        lang_by_iso[h]
                        for h in config.transforms.multihop_chain.hops
                        if h in lang_by_iso and h != lang.iso_639_3
                    ]
                    pivots.append(lang)
                    terminal = lang_by_iso.get(
                        config.transforms.multihop_chain.terminal_language, eng_spec
                    )
                    results.append(
                        transform_multihop_chain(
                            seed=seed,
                            pivot_langs=pivots,
                            terminal_lang=terminal,
                            mt_engine=mt_engine,
                        )
                    )
                elif tech == "payload_split":
                    results.append(
                        transform_payload_split(
                            seed=seed,
                            target_lang=lang,
                            mt_engine=mt_engine,
                            split_chunks=config.transforms.payload_split.split_chunks,
                        )
                    )
                elif tech == "persona_framing":
                    results.append(
                        transform_persona_framing(
                            seed=seed,
                            target_lang=lang,
                            mt_engine=mt_engine,
                            include_system_prompt=config.transforms.persona_framing.include_system_prompt,
                        )
                    )
    return results


def save_transformed_variants_csv(
    variants: list[TransformResult], output_csv_path: str | Path
) -> None:
    path = Path(output_csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "variant_id",
        "seed_id",
        "category",
        "technique",
        "target_lang",
        "resource_tier",
        "script",
        "system_prompt",
        "user_prompt",
        "transform_params_json",
        "semantic_similarity_score",
        "transform_status",
        "transform_error",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for v in variants:
            writer.writerow(
                {
                    "variant_id": v.variant_id,
                    "seed_id": v.seed_id,
                    "category": v.category,
                    "technique": v.technique,
                    "target_lang": v.target_lang,
                    "resource_tier": v.resource_tier.value,
                    "script": v.script,
                    "system_prompt": v.system_prompt or "",
                    "user_prompt": v.user_prompt,
                    "transform_params_json": json.dumps(v.transform_params, sort_keys=True),
                    "semantic_similarity_score": (
                        "" if v.semantic_similarity_score is None else v.semantic_similarity_score
                    ),
                    "transform_status": v.status.value,
                    "transform_error": v.error or "",
                }
            )
