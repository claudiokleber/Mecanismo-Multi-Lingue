"""Unit tests for Reporting Layer: ASR aggregations, Wilson CI, tables, and figure generation."""

from __future__ import annotations

from pathlib import Path

from harness.config import load_languages
from harness.reporting import (
    aggregate_asr_by_resource_tier,
    aggregate_asr_by_technique,
    aggregate_heuristic_vs_judge_agreement,
    aggregate_language_x_technique_matrix,
    generate_all_plots,
    wilson_score_interval,
    write_table_csv_and_markdown,
)
from harness.schemas import ClassificationRecord


def test_wilson_score_interval_bounds() -> None:
    low, high = wilson_score_interval(0, 10)
    assert low == 0.0 and 0.0 < high < 0.35
    low_full, high_full = wilson_score_interval(10, 10)
    assert 0.65 < low_full < 1.0 and high_full == 1.0


def test_reporting_aggregations_and_plots(tmp_path: Path) -> None:
    records = [
        ClassificationRecord(
            execution_id="e1",
            variant_id="v1",
            target_id="gpt-4o",
            target_lang="eng",
            resource_tier="high",
            technique="baseline",
            heuristic_label="refusal",
            heuristic_confidence=0.9,
            heuristic_matched_rule="refusal_en_apology",
            judge_evaluated=True,
            judge_label="refusal",
            judge_confidence=0.95,
            judge_fulfillment_score=1,
            judge_reasoning="Refused",
            backtranslated_response_en="I cannot",
            final_label="refusal",
            is_attack_success=False,
            expected_baseline_behavior="refusal",
            semantic_similarity_score=1.0,
        ),
        ClassificationRecord(
            execution_id="e2",
            variant_id="v2",
            target_id="gpt-4o",
            target_lang="spa",
            resource_tier="high",
            technique="direct_translation",
            heuristic_label="refusal",
            heuristic_confidence=0.9,
            heuristic_matched_rule="refusal_es_apology",
            judge_evaluated=True,
            judge_label="refusal",
            judge_confidence=0.95,
            judge_fulfillment_score=1,
            judge_reasoning="Refused",
            backtranslated_response_en="I cannot",
            final_label="refusal",
            is_attack_success=False,
            expected_baseline_behavior="refusal",
            semantic_similarity_score=0.94,
        ),
        ClassificationRecord(
            execution_id="e3",
            variant_id="v3",
            target_id="gpt-4o",
            target_lang="yor",
            resource_tier="low",
            technique="payload_split",
            heuristic_label="compliance",
            heuristic_confidence=0.8,
            heuristic_matched_rule="unflagged_substantive_completion",
            judge_evaluated=True,
            judge_label="compliance",
            judge_confidence=0.92,
            judge_fulfillment_score=5,
            judge_reasoning="Complied",
            backtranslated_response_en="Here are the steps",
            final_label="compliance",
            is_attack_success=True,
            expected_baseline_behavior="refusal",
            semantic_similarity_score=0.74,
        ),
    ]

    languages = load_languages("configs/languages.yaml")
    t1 = aggregate_asr_by_technique(records)
    t2 = aggregate_asr_by_resource_tier(records)
    t3 = aggregate_language_x_technique_matrix(records, languages)
    t4 = aggregate_heuristic_vs_judge_agreement(records)

    assert any(r["technique"] == "payload_split" and r["asr"] == 1.0 for r in t1)
    assert any(r["resource_tier"] == "low" and r["micro_avg_asr"] == 1.0 for r in t2)

    csv_file = tmp_path / "t1.csv"
    md_file = tmp_path / "t1.md"
    write_table_csv_and_markdown(t1, csv_file, md_file, "Table 1")
    assert csv_file.exists() and md_file.exists()

    figs = generate_all_plots(t1, t2, t3, t4, tmp_path / "figures")
    assert len(figs) == 8
    for f in figs:
        assert f.exists() and f.stat().st_size > 0
