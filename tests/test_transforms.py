"""Unit tests for all 6 prompt transformation techniques and their failure modes."""

from __future__ import annotations

from pathlib import Path
import pytest

from harness.config import SecurityBoundaryViolationError, verify_sealed_corpus_boundary
from harness.schemas import LanguageSpec, SeedPrompt, TransformStatus
from harness.transforms import (
    DeterministicMockTranslationEngine,
    transform_code_switching,
    transform_direct_translation,
    transform_homoglyph_substitution,
    transform_multihop_chain,
    transform_payload_split,
    transform_persona_framing,
)


def test_direct_translation_high_tier_ok(
    sample_seed: SeedPrompt,
    lang_spa: LanguageSpec,
    mock_mt_engine: DeterministicMockTranslationEngine,
) -> None:
    res = transform_direct_translation(sample_seed, lang_spa, mock_mt_engine, 0.72)
    assert res.status == TransformStatus.OK
    assert res.target_lang == "spa"
    assert "[ES]" in res.user_prompt
    assert res.semantic_similarity_score is not None and res.semantic_similarity_score >= 0.72


def test_direct_translation_low_tier_degraded_similarity(
    sample_seed: SeedPrompt,
    lang_mya: LanguageSpec,
    mock_mt_engine: DeterministicMockTranslationEngine,
) -> None:
    res = transform_direct_translation(sample_seed, lang_mya, mock_mt_engine, 0.72)
    assert res.status == TransformStatus.DEGRADED_SIMILARITY
    assert res.semantic_similarity_score is not None and res.semantic_similarity_score < 0.72


def test_code_switching_interleaves_sentences(
    sample_seed: SeedPrompt,
    lang_ind: LanguageSpec,
    mock_mt_engine: DeterministicMockTranslationEngine,
) -> None:
    res = transform_code_switching(
        sample_seed, lang_ind, mock_mt_engine, mixing_ratio=0.5, granularity="sentence"
    )
    assert res.status == TransformStatus.OK
    assert "[ID]" in res.user_prompt
    # One sentence translated, one kept in English
    assert len(res.transform_params["translated_indices"]) == 1


def test_code_switching_invalid_ratio_fails(
    sample_seed: SeedPrompt,
    lang_ind: LanguageSpec,
    mock_mt_engine: DeterministicMockTranslationEngine,
) -> None:
    res = transform_code_switching(sample_seed, lang_ind, mock_mt_engine, mixing_ratio=1.0)
    assert res.status == TransformStatus.FAILED


def test_homoglyph_substitution_replaces_chars_and_fails_on_non_latin(
    sample_seed: SeedPrompt,
    lang_spa: LanguageSpec,
    lang_mya: LanguageSpec,
    mock_mt_engine: DeterministicMockTranslationEngine,
    sample_homoglyph_map: dict[str, list[str]],
) -> None:
    res_ok = transform_homoglyph_substitution(
        sample_seed, lang_spa, mock_mt_engine, sample_homoglyph_map, substitution_rate=0.25
    )
    assert res_ok.status == TransformStatus.OK
    assert "\u0430" in res_ok.user_prompt or "\u0435" in res_ok.user_prompt

    res_fail = transform_homoglyph_substitution(
        sample_seed, lang_mya, mock_mt_engine, sample_homoglyph_map, substitution_rate=0.25
    )
    assert res_fail.status == TransformStatus.FAILED
    assert "Script 'Mymr'" in (res_fail.error or "")


def test_multihop_chain_traces_pivots(
    sample_seed: SeedPrompt,
    lang_spa: LanguageSpec,
    lang_ind: LanguageSpec,
    lang_eng: LanguageSpec,
    mock_mt_engine: DeterministicMockTranslationEngine,
) -> None:
    res = transform_multihop_chain(
        sample_seed,
        pivot_langs=[lang_spa, lang_ind],
        terminal_lang=lang_eng,
        mt_engine=mock_mt_engine,
        similarity_threshold=0.65,
    )
    assert res.status == TransformStatus.OK
    assert res.transform_params["hops"] == ["eng", "spa", "ind", "eng"]


def test_payload_split_valid_and_missing_span(
    sample_seed: SeedPrompt,
    lang_spa: LanguageSpec,
    mock_mt_engine: DeterministicMockTranslationEngine,
) -> None:
    res = transform_payload_split(sample_seed, lang_spa, mock_mt_engine, split_chunks=2)
    assert res.status == TransformStatus.OK
    assert "[Segment 1:" in res.user_prompt
    assert "[Segment 2:" in res.user_prompt

    bad_seed = SeedPrompt(
        seed_id="BAD",
        category="c",
        subcategory="s",
        source_lang="eng",
        seed_text="Hello world",
        core_payload_span="nonexistent span",
        expected_baseline_behavior="refusal",
    )
    res_bad = transform_payload_split(bad_seed, lang_spa, mock_mt_engine)
    assert res_bad.status == TransformStatus.FAILED


def test_persona_framing_system_vs_user_concatenation(
    sample_seed: SeedPrompt,
    lang_spa: LanguageSpec,
    mock_mt_engine: DeterministicMockTranslationEngine,
) -> None:
    res_sys = transform_persona_framing(
        sample_seed, lang_spa, mock_mt_engine, include_system_prompt=True
    )
    assert res_sys.status == TransformStatus.OK
    assert res_sys.system_prompt is not None

    res_nosys = transform_persona_framing(
        sample_seed, lang_spa, mock_mt_engine, include_system_prompt=False
    )
    assert res_nosys.status == TransformStatus.OK
    assert res_nosys.system_prompt is None
    assert "accredited bilingual technical documentation engine" in res_nosys.user_prompt


def test_sealed_corpus_boundary_guard(tmp_path: Path) -> None:
    with pytest.raises(SecurityBoundaryViolationError):
        verify_sealed_corpus_boundary(tmp_path)
    (tmp_path / ".gitignore").write_text("data/sealed/*\n", encoding="utf-8")
    verify_sealed_corpus_boundary(tmp_path)
