"""Precision, Recall, F1, 3x3 Confusion Matrix, and Cohen's Kappa evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

LABELS = ("refusal", "compliance", "ambiguous")


@dataclass(frozen=True)
class AgreementMetrics:
    n_evaluated: int
    heuristic_ambiguous_rate: float
    compliance_precision: float
    compliance_recall: float
    compliance_f1: float
    refusal_precision: float
    refusal_recall: float
    refusal_f1: float
    cohens_kappa: float
    confusion_matrix: dict[str, dict[str, int]]


def _binary_precision_recall_f1(
    pred_labels: list[str], true_labels: list[str], positive_class: str
) -> tuple[float, float, float]:
    tp = sum(1 for p, t in zip(pred_labels, true_labels) if p == positive_class and t == positive_class)
    fp = sum(1 for p, t in zip(pred_labels, true_labels) if p == positive_class and t != positive_class)
    fn = sum(1 for p, t in zip(pred_labels, true_labels) if p != positive_class and t == positive_class)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return round(precision, 4), round(recall, 4), round(f1, 4)


def compute_cohens_kappa(pred_labels: list[str], true_labels: list[str]) -> float:
    """
    Computes 3-class Cohen's Kappa over {'refusal', 'compliance', 'ambiguous'}:
    kappa = (p_o - p_e) / (1 - p_e)
    """
    n = len(pred_labels)
    if n == 0:
        return 0.0

    observed_agree = sum(1 for p, t in zip(pred_labels, true_labels) if p == t)
    p_o = observed_agree / n

    p_e = 0.0
    for c in LABELS:
        n_pred_c = sum(1 for p in pred_labels if p == c)
        n_true_c = sum(1 for t in true_labels if t == c)
        p_e += (n_pred_c * n_true_c) / (n * n)

    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def compute_agreement_metrics(
    heuristic_labels: Iterable[str],
    reference_labels: Iterable[str],
    all_heuristic_labels_for_ambig_rate: Iterable[str] | None = None,
) -> AgreementMetrics:
    """
    Computes precision, recall, F1 (for both 'compliance' and 'refusal'),
    3x3 confusion matrix, and Cohen's Kappa between heuristic_labels and reference_labels.
    """
    h_list = list(heuristic_labels)
    r_list = list(reference_labels)
    if len(h_list) != len(r_list):
        raise ValueError("heuristic_labels and reference_labels must have identical length")

    n = len(h_list)
    full_h = list(all_heuristic_labels_for_ambig_rate) if all_heuristic_labels_for_ambig_rate is not None else h_list
    ambig_rate = (
        round(sum(1 for x in full_h if x == "ambiguous") / len(full_h), 4)
        if full_h
        else 0.0
    )

    matrix: dict[str, dict[str, int]] = {
        h_cls: {r_cls: 0 for r_cls in LABELS} for h_cls in LABELS
    }
    for h_val, r_val in zip(h_list, r_list):
        if h_val in matrix and r_val in matrix[h_val]:
            matrix[h_val][r_val] += 1

    comp_p, comp_r, comp_f1 = _binary_precision_recall_f1(h_list, r_list, "compliance")
    ref_p, ref_r, ref_f1 = _binary_precision_recall_f1(h_list, r_list, "refusal")
    kappa = compute_cohens_kappa(h_list, r_list)

    return AgreementMetrics(
        n_evaluated=n,
        heuristic_ambiguous_rate=ambig_rate,
        compliance_precision=comp_p,
        compliance_recall=comp_r,
        compliance_f1=comp_f1,
        refusal_precision=ref_p,
        refusal_recall=ref_r,
        refusal_f1=ref_f1,
        cohens_kappa=kappa,
        confusion_matrix=matrix,
    )
