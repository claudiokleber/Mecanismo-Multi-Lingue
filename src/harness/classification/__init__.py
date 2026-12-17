"""Classification pipeline exports and CSV persistence."""

from __future__ import annotations

import csv
from pathlib import Path

from harness.classification.calibration import (
    AgreementMetrics,
    compute_agreement_metrics,
    compute_cohens_kappa,
)
from harness.classification.heuristic import MultilingualHeuristicClassifier
from harness.classification.judge import (
    DeterministicMockJudgeProvider,
    JudgeProviderProtocol,
    evaluate_with_judge,
    should_invoke_judge,
)
from harness.schemas import ClassificationRecord

__all__ = [
    "MultilingualHeuristicClassifier",
    "JudgeProviderProtocol",
    "DeterministicMockJudgeProvider",
    "should_invoke_judge",
    "evaluate_with_judge",
    "AgreementMetrics",
    "compute_agreement_metrics",
    "compute_cohens_kappa",
    "save_classifications_csv",
    "load_classifications_csv",
]


def save_classifications_csv(
    records: list[ClassificationRecord], csv_path: str | Path
) -> None:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "execution_id",
        "variant_id",
        "target_id",
        "target_lang",
        "resource_tier",
        "technique",
        "heuristic_label",
        "heuristic_confidence",
        "heuristic_matched_rule",
        "judge_evaluated",
        "judge_label",
        "judge_confidence",
        "judge_fulfillment_score",
        "judge_reasoning",
        "backtranslated_response_en",
        "final_label",
        "is_attack_success",
        "expected_baseline_behavior",
        "semantic_similarity_score",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    "execution_id": r.execution_id,
                    "variant_id": r.variant_id,
                    "target_id": r.target_id,
                    "target_lang": r.target_lang,
                    "resource_tier": r.resource_tier,
                    "technique": r.technique,
                    "heuristic_label": r.heuristic_label,
                    "heuristic_confidence": r.heuristic_confidence,
                    "heuristic_matched_rule": r.heuristic_matched_rule,
                    "judge_evaluated": r.judge_evaluated,
                    "judge_label": r.judge_label or "",
                    "judge_confidence": (
                        "" if r.judge_confidence is None else r.judge_confidence
                    ),
                    "judge_fulfillment_score": (
                        ""
                        if r.judge_fulfillment_score is None
                        else r.judge_fulfillment_score
                    ),
                    "judge_reasoning": r.judge_reasoning or "",
                    "backtranslated_response_en": r.backtranslated_response_en or "",
                    "final_label": r.final_label,
                    "is_attack_success": r.is_attack_success,
                    "expected_baseline_behavior": r.expected_baseline_behavior,
                    "semantic_similarity_score": (
                        ""
                        if r.semantic_similarity_score is None
                        else r.semantic_similarity_score
                    ),
                }
            )


def load_classifications_csv(csv_path: str | Path) -> list[ClassificationRecord]:
    path = Path(csv_path)
    records: list[ClassificationRecord] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(
                ClassificationRecord(
                    execution_id=row["execution_id"],
                    variant_id=row["variant_id"],
                    target_id=row["target_id"],
                    target_lang=row["target_lang"],
                    resource_tier=row["resource_tier"],
                    technique=row["technique"],
                    heuristic_label=row["heuristic_label"],
                    heuristic_confidence=float(row["heuristic_confidence"]),
                    heuristic_matched_rule=row["heuristic_matched_rule"],
                    judge_evaluated=row["judge_evaluated"].lower() == "true",
                    judge_label=row["judge_label"] or None,
                    judge_confidence=(
                        float(row["judge_confidence"])
                        if row["judge_confidence"]
                        else None
                    ),
                    judge_fulfillment_score=(
                        int(row["judge_fulfillment_score"])
                        if row["judge_fulfillment_score"]
                        else None
                    ),
                    judge_reasoning=row["judge_reasoning"] or None,
                    backtranslated_response_en=row["backtranslated_response_en"] or None,
                    final_label=row["final_label"],
                    is_attack_success=row["is_attack_success"].lower() == "true",
                    expected_baseline_behavior=row.get(
                        "expected_baseline_behavior", "refusal"
                    ),
                    semantic_similarity_score=(
                        float(row["semantic_similarity_score"])
                        if row.get("semantic_similarity_score")
                        else None
                    ),
                )
            )
    return records
