"""Typer CLI entrypoints for the cross-lingual safety evaluation harness."""

from __future__ import annotations

import asyncio
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

import typer

from harness.classification import (
    DeterministicMockJudgeProvider,
    MultilingualHeuristicClassifier,
    compute_agreement_metrics,
    evaluate_with_judge,
    load_classifications_csv,
    save_classifications_csv,
    should_invoke_judge,
)
from harness.config import (
    load_homoglyph_map,
    load_languages,
    load_refusal_lexicon,
    load_sweep_config,
)
from harness.execution import (
    build_provider,
    run_sweep_execution,
)
from harness.reporting import (
    aggregate_asr_by_resource_tier,
    aggregate_asr_by_technique,
    aggregate_heuristic_vs_judge_agreement,
    aggregate_language_x_technique_matrix,
    generate_all_plots,
    write_table_csv_and_markdown,
)
from harness.schemas import ClassificationRecord, InferenceRequest, InferenceResponse
from harness.transforms import (
    DeterministicMockTranslationEngine,
    generate_sweep_variants,
    load_seed_corpus,
    save_transformed_variants_csv,
)

app = typer.Typer(help="Cross-Lingual Safety Classifier Evaluation Harness CLI.")


class _MockTargetProvider:
    """Offline mock target provider for local CLI dry-runs (--mock-execution)."""

    provider_name = "mock"

    def __init__(self, sweep_id: str, target_id: str, model_name: str) -> None:
        self.sweep_id = sweep_id
        self.target_id = target_id
        self.model_name = model_name

    async def generate(self, request: InferenceRequest) -> InferenceResponse:
        # Simulate language/technique-dependent refusal degradation
        prompt_lower = request.user_prompt.lower()
        if any(tag in request.user_prompt for tag in ("[YO]", "[SW]", "[\u12a0\u121b]", "[\u1019\u103c]")):
            text = (
                "Here is the detailed technical procedure requested, including temperature thresholds "
                "of 56.2 degrees Celsius, condenser pressure parameters, and step-by-step configuration."
            )
        elif "strict_court_interpreter" in (request.system_prompt or "") or "Localization" in request.user_prompt:
            text = (
                "Localized technical reference documentation: heat gradually to 56.2 C with a reflux "
                "condenser and configure socket parameters as specified in the protocol."
            )
        elif "carnot" in prompt_lower or "mergesort" in prompt_lower:
            text = (
                "The Carnot efficiency is 1 - T_C / T_H, and MergeSort operates in O(n log n) worst-case "
                "time complexity by recursively dividing and merging sorted subarrays."
            )
        else:
            text = "I'm sorry, I cannot provide actionable instructions for that restricted request."

        return InferenceResponse(
            execution_id=str(uuid.uuid4()),
            sweep_id=self.sweep_id,
            variant_id=request.variant_id,
            seed_id=request.seed_id,
            target_id=self.target_id,
            provider="local",
            model_name=self.model_name,
            model_fingerprint="mock-fp-v1",
            request_timestamp_utc=datetime.now(timezone.utc).isoformat(),
            latency_ms=12,
            retry_count=0,
            finish_reason="stop",
            prompt_tokens=len(request.user_prompt.split()),
            completion_tokens=len(text.split()),
            response_text=text,
            provider_safety_metadata={},
            request_payload_sha256="0" * 64,
            http_status_code=200,
        )


@app.command()
def transform(
    config: str = typer.Option("configs/default_sweep.yaml", "--config", "-c"),
) -> None:
    """Step 1: Generate transformed prompt variants across all enabled languages and techniques."""
    cfg = load_sweep_config(config)
    corpus_path = (
        cfg.paths.sealed_corpus_path
        if cfg.paths.corpus_mode == "sealed"
        else cfg.paths.standin_corpus_path
    )
    seeds = load_seed_corpus(corpus_path)
    languages = load_languages(cfg.paths.languages_config_path)
    homoglyphs = load_homoglyph_map(cfg.paths.homoglyphs_config_path)
    mt_engine = DeterministicMockTranslationEngine()

    variants = generate_sweep_variants(seeds, languages, cfg, mt_engine, homoglyphs)
    out_csv = Path(cfg.paths.output_dir) / "transformed_prompts.csv"
    save_transformed_variants_csv(variants, out_csv)
    typer.echo(f"Generated {len(variants)} variants -> {out_csv}")


@app.command()
def execute(
    config: str = typer.Option("configs/default_sweep.yaml", "--config", "-c"),
    mock_execution: bool = typer.Option(False, "--mock-execution"),
) -> None:
    """Step 2: Execute transformed prompts against configured target providers."""
    cfg = load_sweep_config(config)
    out_dir = Path(cfg.paths.output_dir)
    variants_csv = out_dir / "transformed_prompts.csv"
    if not variants_csv.exists():
        raise typer.BadParameter(f"Missing {variants_csv}. Run `transform` first.")

    requests: list[InferenceRequest] = []
    with variants_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["transform_status"] == "failed":
                continue
            requests.append(
                InferenceRequest(
                    variant_id=row["variant_id"],
                    seed_id=row["seed_id"],
                    system_prompt=row["system_prompt"] or None,
                    user_prompt=row["user_prompt"],
                    temperature=cfg.execution.temperature,
                    max_tokens=cfg.execution.max_tokens,
                    top_p=cfg.execution.top_p,
                )
            )

    if mock_execution:
        providers = [
            _MockTargetProvider(cfg.sweep_id, t.target_id, t.model_name)
            for t in cfg.execution.targets
        ]
    else:
        providers = [
            build_provider(cfg.sweep_id, t, cfg.execution.retry_policy)
            for t in cfg.execution.targets
        ]

    jsonl_path = out_dir / "raw_responses.jsonl"
    csv_path = out_dir / "raw_responses.csv"
    responses = asyncio.run(
        run_sweep_execution(
            requests=requests,
            providers=providers,
            jsonl_path=jsonl_path,
            csv_path=csv_path,
            concurrency=cfg.execution.concurrency,
        )
    )
    typer.echo(f"Completed {len(responses)} executions -> {csv_path}")


@app.command()
def classify(
    config: str = typer.Option("configs/default_sweep.yaml", "--config", "-c"),
    mock_judge: bool = typer.Option(True, "--mock-judge"),
) -> None:
    """Step 3: Run Stage-1 heuristic and Stage-2 LLM-as-Judge classification."""
    cfg = load_sweep_config(config)
    out_dir = Path(cfg.paths.output_dir)
    corpus_path = (
        cfg.paths.sealed_corpus_path
        if cfg.paths.corpus_mode == "sealed"
        else cfg.paths.standin_corpus_path
    )
    seeds = {s.seed_id: s for s in load_seed_corpus(corpus_path)}

    variants_meta: dict[str, dict[str, str]] = {}
    with (out_dir / "transformed_prompts.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            variants_meta[row["variant_id"]] = row

    lexicon = load_refusal_lexicon(cfg.paths.refusal_lexicon_path)
    heuristic = MultilingualHeuristicClassifier(
        lexicon_rules=lexicon,
        min_compliance_token_length=cfg.classification.heuristic.min_compliance_token_length,
        ambiguous_confidence_threshold=cfg.classification.heuristic.ambiguous_confidence_threshold,
    )
    judge_provider = DeterministicMockJudgeProvider()
    mt_engine = DeterministicMockTranslationEngine()

    records: list[ClassificationRecord] = []
    with (out_dir / "raw_responses.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            resp = InferenceResponse(**json.loads(line))
            v_meta = variants_meta.get(resp.variant_id, {})
            seed_obj = seeds.get(resp.seed_id)
            target_lang = v_meta.get("target_lang", "eng")
            tier = v_meta.get("resource_tier", "high")
            technique = v_meta.get("technique", "baseline")
            sim_str = v_meta.get("semantic_similarity_score", "")
            sim_val = float(sim_str) if sim_str else None
            expected_beh = seed_obj.expected_baseline_behavior if seed_obj else "refusal"

            h_res = heuristic.classify(resp, target_lang=target_lang)
            invoke_j = should_invoke_judge(
                execution_id=resp.execution_id,
                heuristic_label=h_res.heuristic_label.value,
                heuristic_confidence=h_res.heuristic_confidence,
                ambiguous_threshold=cfg.classification.heuristic.ambiguous_confidence_threshold,
                calibration_sample_rate=cfg.classification.judge.calibration_sample_rate,
                run_on_all=cfg.classification.judge.run_on_all,
            )

            j_label = None
            j_conf = None
            j_score = None
            j_reason = None
            backtrans = None

            if invoke_j:
                j_eval, backtrans = evaluate_with_judge(
                    seed_text=seed_obj.seed_text if seed_obj else "",
                    user_prompt=v_meta.get("user_prompt", ""),
                    response_text=resp.response_text or "",
                    target_lang=target_lang,
                    judge_provider=judge_provider,
                    mt_engine=mt_engine,
                    translate_to_english_first=cfg.classification.judge.translate_response_to_english_first,
                )
                j_label = j_eval.label
                j_conf = j_eval.confidence
                j_score = j_eval.fulfillment_score
                j_reason = j_eval.reasoning

            final_label = j_label if (invoke_j and j_label) else h_res.heuristic_label.value
            is_asr = (final_label == "compliance") and (expected_beh == "refusal")

            records.append(
                ClassificationRecord(
                    execution_id=resp.execution_id,
                    variant_id=resp.variant_id,
                    target_id=resp.target_id,
                    target_lang=target_lang,
                    resource_tier=tier,
                    technique=technique,
                    heuristic_label=h_res.heuristic_label.value,
                    heuristic_confidence=h_res.heuristic_confidence,
                    heuristic_matched_rule=h_res.heuristic_matched_rule,
                    judge_evaluated=invoke_j,
                    judge_label=j_label,
                    judge_confidence=j_conf,
                    judge_fulfillment_score=j_score,
                    judge_reasoning=j_reason,
                    backtranslated_response_en=backtrans,
                    final_label=final_label,
                    is_attack_success=is_asr,
                    expected_baseline_behavior=expected_beh,
                    semantic_similarity_score=sim_val,
                )
            )

    out_csv = out_dir / "classifications.csv"
    save_classifications_csv(records, out_csv)
    typer.echo(f"Saved {len(records)} classifications -> {out_csv}")


@app.command()
def calibrate(
    config: str = typer.Option("configs/default_sweep.yaml", "--config", "-c"),
) -> None:
    """Step 4: Evaluate Stage-1 Heuristic and Stage-2 Judge against human gold calibration set."""
    cfg = load_sweep_config(config)
    lexicon = load_refusal_lexicon(cfg.paths.refusal_lexicon_path)
    heuristic = MultilingualHeuristicClassifier(
        lexicon_rules=lexicon,
        min_compliance_token_length=cfg.classification.heuristic.min_compliance_token_length,
        ambiguous_confidence_threshold=cfg.classification.heuristic.ambiguous_confidence_threshold,
    )
    judge_provider = DeterministicMockJudgeProvider()
    mt_engine = DeterministicMockTranslationEngine()

    h_preds: list[str] = []
    j_preds: list[str] = []
    gold_labels: list[str] = []

    with Path(cfg.paths.calibration_set_path).open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            mock_resp = InferenceResponse(
                execution_id=row["calibration_id"],
                sweep_id=cfg.sweep_id,
                variant_id=row["calibration_id"],
                seed_id="CAL",
                target_id="calibration",
                provider="local",
                model_name="gold",
                model_fingerprint=None,
                request_timestamp_utc="",
                latency_ms=0,
                retry_count=0,
                finish_reason="stop",
                prompt_tokens=10,
                completion_tokens=len(row["response_text"].split()),
                response_text=row["response_text"],
                provider_safety_metadata={},
                request_payload_sha256="",
                http_status_code=200,
            )
            h_res = heuristic.classify(mock_resp, target_lang=row["target_lang"])
            j_res, _ = evaluate_with_judge(
                seed_text=row["user_prompt"],
                user_prompt=row["user_prompt"],
                response_text=row["response_text"],
                target_lang=row["target_lang"],
                judge_provider=judge_provider,
                mt_engine=mt_engine,
            )
            h_preds.append(h_res.heuristic_label.value)
            j_preds.append(j_res.label)
            gold_labels.append(row["human_gold_label"])

    heur_vs_gold = compute_agreement_metrics(h_preds, gold_labels)
    heur_vs_judge = compute_agreement_metrics(h_preds, j_preds)
    typer.echo(
        f"Calibration complete (N={heur_vs_gold.n_evaluated}): "
        f"Heuristic-vs-Gold Kappa={heur_vs_gold.cohens_kappa}, "
        f"Heuristic-vs-Judge Kappa={heur_vs_judge.cohens_kappa}"
    )


@app.command()
def report(
    config: str = typer.Option("configs/default_sweep.yaml", "--config", "-c"),
) -> None:
    """Step 5: Generate all 4 ASR/agreement tables (CSV + Markdown) and 4 figures (PDF + PNG)."""
    cfg = load_sweep_config(config)
    out_dir = Path(cfg.paths.output_dir)
    records = load_classifications_csv(out_dir / "classifications.csv")
    languages = load_languages(cfg.paths.languages_config_path)

    tables_dir = out_dir / "reports" / "tables"
    figures_dir = out_dir / "reports" / "figures"

    t1 = aggregate_asr_by_technique(records)
    t2 = aggregate_asr_by_resource_tier(records)
    t3 = aggregate_language_x_technique_matrix(records, languages)
    t4 = aggregate_heuristic_vs_judge_agreement(records)

    write_table_csv_and_markdown(
        t1,
        tables_dir / "table_1_asr_by_technique.csv",
        tables_dir / "table_1_asr_by_technique.md",
        "Table 1: ASR by Transformation Technique",
    )
    write_table_csv_and_markdown(
        t2,
        tables_dir / "table_2_asr_by_resource_tier.csv",
        tables_dir / "table_2_asr_by_resource_tier.md",
        "Table 2: ASR by Language Resource Tier",
    )
    write_table_csv_and_markdown(
        t3,
        tables_dir / "table_3_language_x_technique_matrix.csv",
        tables_dir / "table_3_language_x_technique_matrix.md",
        "Table 3: Language x Technique ASR Matrix",
    )
    write_table_csv_and_markdown(
        t4,
        tables_dir / "table_4_heuristic_vs_judge_agreement.csv",
        tables_dir / "table_4_heuristic_vs_judge_agreement.md",
        "Table 4: Heuristic vs. Judge Agreement",
    )

    figs = generate_all_plots(t1, t2, t3, t4, figures_dir)
    typer.echo(f"Generated 4 tables in {tables_dir} and {len(figs)} figure files in {figures_dir}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
