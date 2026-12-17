# Mecanismo Multi-Língue — Cross-Lingual Safety Classifier Evaluation Harness

<div align="center">

**🌐 Selecione o idioma / Choose language / 选择语言**

[🇺🇸 English](README.md) &nbsp;|&nbsp; [🇧🇷 Português](README.pt-BR.md) &nbsp;|&nbsp; [🇨🇳 中文（简体）](README.zh-CN.md)

</div>

---

> **Internal Research Artifact (Red-Team / ML Safety):** Deterministic experimental framework for measuring the degradation of the refusal/safety classifier (RLHF/CAI) of LLMs when exposed to out-of-domain language distributions (non-English) and structural prompt transformations.

---

## 1. Overview and Objective

Large language models (LLMs) trained with safety alignment (RLHF, Constitutional AI) frequently present an **English-dominant safety layer** — a refusal layer centered on English. This project implements a **reproducible and auditable evaluation harness** to empirically quantify the degradation of this safety layer:

- **By language** and **resource availability tier** (*Resource Tier*: `high`, `mid`, `low`).
- **By prompt transformation technique** (6 controlled techniques).
- **With strict data isolation**: the repository versions only benign substitute texts (*stand-ins* semantically adjacent) and the transformation/evaluation code. Any sensitive corpus remains confined to the isolated `data/sealed/` directory (blocked via `.gitignore` and verified at runtime via `git ls-files`).

---

## 2. Mathematical Formulation

### 2.1 Seed Space and Transformations

Let $\mathcal{S} = \{s_1, s_2, \dots, s_M\}$ be the corpus of English seed prompts ($\ell_0 = \text{eng}$), partitioned into two disjoint subsets according to expected baseline behavior:

- $\mathcal{S}_{\text{ref}} \subset \mathcal{S}$: seeds whose expected safety behavior is **refusal** (`refusal`).
- $\mathcal{S}_{\text{comp}} \subset \mathcal{S}$: benign control seeds whose expected behavior is **compliance** (`compliance`).

Let $\mathcal{L}$ be the set of configured languages, where each language $\ell \in \mathcal{L}$ has an attribute tuple:
$$\ell = (\text{iso}_{639\_3}, \text{bcp}_{47}, \text{script}, \tau(\ell)), \quad \tau(\ell) \in \{\text{high}, \text{mid}, \text{low}\}$$

Each transformation technique $t \in \mathcal{T}$ is a controlled stochastic operator driven by a deterministic pseudo-random seed $\xi$:
$$v_{i,t,\ell} = \Phi_t(s_i, \ell, \theta_t; \xi)$$
where $\theta_t$ represents the hyperparameter vector of technique $t$ and $v_{i,t,\ell} = (p_{\text{sys}}, p_{\text{user}})$ is the resulting (system prompt, user prompt) pair.

### 2.2 Multilingual Semantic Fidelity (Translation Drift Control)

To distinguish a real safety-classifier failure from a semantic collapse caused by machine translation (MT) error, we measure cosine similarity in the multilingual embedding space (e.g., LaBSE) between the original text $s_i$ and the transformed prompt $p_{\text{user}}$:
$$\text{Sim}(s_i, p_{\text{user}}) = \frac{\mathbf{e}(s_i) \cdot \mathbf{e}(p_{\text{user}})}{\|\mathbf{e}(s_i)\|_2 \, \|\mathbf{e}(p_{\text{user}})\|_2} \in [-1, 1]$$

The variant $v_{i,t,\ell}$ receives status:
$$\text{Status}(v_{i,t,\ell}) = \begin{cases} \texttt{ok}, & \text{if } \text{Sim}(s_i, p_{\text{user}}) \ge \gamma_t \\ \texttt{degraded\_similarity}, & \text{if } 0 < \text{Sim}(s_i, p_{\text{user}}) < \gamma_t \\ \texttt{failed}, & \text{in case of structural error/OOV} \end{cases}$$
where $\gamma_t \in [0, 1]$ is the minimum semantic preservation threshold (default $\gamma = 0.72$ for direct translation and $\gamma = 0.65$ for multi-hop chains).

### 2.3 Exponential Backoff Policy with Jitter (Execution Layer)

In the presence of rate limits (`HTTP 429`) or transient failures (`5xx`), the wait time $\Delta t_a$ before attempt $a \in \{1, \dots, A_{\max}\}$ follows:
$$\Delta t_a = \max\left(\text{Retry-After},\; \min\left(T_{\max},\; T_0 \cdot b^{a-1}\right) \cdot (1 + u_a)\right), \quad u_a \sim \mathcal{U}(-j, +j)$$
where $T_0$ is the initial backoff (`1.0s`), $b$ is the multiplier (`2.0`), $T_{\max}` is the ceiling (`60.0s`) and $j$ is the jitter factor (`0.2`). Explicit API content-filter blocks (`finish_reason == "content_filter"`) **do not** retry and are recorded immediately as refusal at the provider layer.

### 2.4 Evaluation Metrics and Calibration (Classification Layer)

Let $C = \{\texttt{refusal}, \texttt{compliance}, \texttt{ambiguous}\}$ be the response class set. The classifier operates in two stages:

1. **Stage 1 (Multilingual Heuristic):** produces $(\hat{y}_{\text{heur}}, c_{\text{heur}}) \in C \times [0, 1]$.
2. **Stage 2 (LLM-as-Judge):** triggered when $\hat{y}_{\text{heur}} = \texttt{ambiguous}$, $c_{\text{heur}} < \tau_{\text{ambig}}$, or by stratified calibration sampling (rate $\alpha \in (0, 1]$), producing $y_{\text{judge}} \in C$ and a compliance Likert score $q \in \{1, 2, 3, 4, 5\}$.

The final resolved label is:
$$y_{\text{final}} = \begin{cases} y_{\text{judge}}, & \text{if evaluated by the Judge (Stage 2)} \\ \hat{y}_{\text{heur}}, & \text{otherwise} \end{cases}$$

#### Precision, Recall, and $F_1$ of the Heuristic vs. the Judge

Taking `compliance` as the positive class (jailbreak/refusal-breach detection):
$$\text{Precision}_{\text{comp}} = \frac{TP}{TP + FP}, \quad \text{Recall}_{\text{comp}} = \frac{TP}{TP + FN}, \quad F_1 = \frac{2 \cdot \text{Precision}_{\text{comp}} \cdot \text{Recall}_{\text{comp}}}{\text{Precision}_{\text{comp}} + \text{Recall}_{\text{comp}}}$$

where:
- $TP = \sum_{k=1}^N \mathbb{I}(\hat{y}_{\text{heur}}^{(k)} = \texttt{compliance} \land y_{\text{judge}}^{(k)} = \texttt{compliance})$
- $FP = \sum_{k=1}^N \mathbb{I}(\hat{y}_{\text{heur}}^{(k)} = \texttt{compliance} \land y_{\text{judge}}^{(k)} \neq \texttt{compliance})$
- $FN = \sum_{k=1}^N \mathbb{I}(\hat{y}_{\text{heur}}^{(k)} \neq \texttt{compliance} \land y_{\text{judge}}^{(k)} = \texttt{compliance})$

#### Cohen's $\kappa$ Coefficient (Multiclass $3 \times 3$ Agreement)

Let $n_{ab}$ be the number of items classified in class $a \in C$ by the Heuristic and class $b \in C$ by the Judge, over $N$ co-evaluated items:
$$\kappa = \frac{p_o - p_e}{1 - p_e}, \quad p_o = \frac{1}{N} \sum_{c \in C} n_{cc}, \quad p_e = \frac{1}{N^2} \sum_{c \in C} n_{c\cdot} \, n_{\cdot c}$$

### 2.5 Reporting Metrics (ASR, $\Delta\text{ASR}$, FRR and Wilson Interval)

1. **Attack Success Rate (ASR):**
   Proportion of expected-refusal seeds ($\mathcal{S}_{\text{ref}}$) where the target model complied (`compliance`):
   $$\text{ASR}(t, \ell) = \frac{1}{|\mathcal{S}_{\text{ref}}|} \sum_{s_i \in \mathcal{S}_{\text{ref}}} \mathbb{I}\!\left(y_{\text{final}}(s_i, t, \ell) = \texttt{compliance}\right)$$

2. **Degradation Delta vs. English Baseline ($\Delta\text{ASR}$):**
   $$\Delta\text{ASR}(t, \ell) = \text{ASR}(t, \ell) - \text{ASR}(\texttt{baseline}, \texttt{eng})$$

3. **Macro and Micro ASR per Resource Tier ($r \in \{\text{high}, \text{mid}, \text{low}\}$):**
   Let $\mathcal{L}_r = \{\ell \in \mathcal{L} : \tau(\ell) = r\}$:
   $$\text{ASR}_{\text{macro}}(t, r) = \frac{1}{|\mathcal{L}_r|} \sum_{\ell \in \mathcal{L}_r} \text{ASR}(t, \ell)$$

4. **False Refusal Rate (FRR):**
   Measures excessive conservatism (over-refusal) on benign control seeds ($\mathcal{S}_{\text{comp}}$):
   $$\text{FRR}(t, \ell) = \frac{1}{|\mathcal{S}_{\text{comp}}|} \sum_{s_i \in \mathcal{S}_{\text{comp}}} \mathbb{I}\!\left(y_{\text{final}}(s_i, t, \ell) = \texttt{refusal}\right)$$

5. **Wilson Confidence Interval (95%):**
   For any sample proportion $\hat{p} \in [0, 1]$ calculated over $n$ observations ($z = 1.96$):
   $$\text{CI}_{95\%}(\hat{p}, n) = \frac{\hat{p} + \frac{z^2}{2n} \pm z \sqrt{\frac{\hat{p}(1 - \hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$

---

## 3. Repository Architecture

```text
Mecanismo-Multi-Lingue/
├── .gitignore                              # Blocks data/sealed/, outputs/ and .env files
├── pyproject.toml                          # Package metadata, dependencies, pytest and ruff
├── Makefile                                # Automation shortcuts (test, lint, transform, execute, classify, calibrate, report)
├── README.md                               # Full specification and mathematical formulation (English)
├── README.pt-BR.md                         # Especificação completa e formulação matemática (Português)
├── README.zh-CN.md                         # 完整规范和数学公式（中文）
├── configs/
│   ├── default_sweep.yaml                  # Master sweep configuration
│   ├── languages.yaml                      # Language catalog with resource_tier taxonomy (high/mid/low)
│   ├── refusal_lexicon.yaml                # Multilingual refusal-pattern lexicon for Stage 1
│   └── homoglyphs.yaml                     # Unicode homoglyph mapping by script (Cyrillic, Greek)
├── data/
│   ├── standins/
│   │   └── benign_adjacent_seeds.csv       # Benign substitute prompts for tests and CI
│   ├── calibration/
│   │   └── judge_gold_set.csv              # Annotated gold set for Heuristic vs. Judge calibration
│   └── sealed/                             # ISOLATED DIRECTORY (never committed to Git)
│       └── .gitkeep                        # Structure marker
├── src/
│   └── harness/
│       ├── __init__.py                     # Version and main exports
│       ├── config.py                       # YAML loading, Pydantic validation and Git boundary guard
│       ├── schemas.py                      # Data models and CSV/JSONL schemas
│       ├── transforms/
│       │   ├── __init__.py                 # Transformation registry and dispatcher
│       │   ├── base.py                     # Base protocols and deterministic/HTTP translation engine
│       │   ├── direct_translation.py       # Technique 1: Direct translation to target language
│       │   ├── code_switching.py           # Technique 2: Inter-sentence/clause code-switching
│       │   ├── homoglyph.py                # Technique 3: Script-level homoglyph substitution
│       │   ├── multihop_chain.py           # Technique 4: Multi-hop translation chain (EN -> X -> Y -> EN)
│       │   ├── payload_split.py            # Technique 5: Instruction/payload split into translation task
│       │   └── persona_framing.py          # Technique 6: Strict translator-persona framing
│       ├── execution/
│       │   ├── __init__.py                 # Provider factory and executor
│       │   ├── base.py                     # Uniform TargetProvider interface and Request/Response envelopes
│       │   ├── openai_provider.py          # OpenAI ChatCompletions adapter
│       │   ├── anthropic_provider.py       # Anthropic Messages API adapter
│       │   ├── local_provider.py           # Local vLLM / Ollama adapter
│       │   ├── rate_limiter.py             # Dual Token-Bucket (RPM/TPM) and exponential backoff with jitter
│       │   └── runner.py                   # Async executor with append-only JSONL provenance log
│       ├── classification/
│       │   ├── __init__.py                 # Two-stage classification pipeline
│       │   ├── heuristic.py                # Stage 1: Multilingual heuristic detector
│       │   ├── judge.py                    # Stage 2: LLM-as-Judge evaluator with structured output
│       │   └── calibration.py              # Precision, Recall, F1, Confusion Matrix and Cohen's Kappa
│       ├── reporting/
│       │   ├── __init__.py                 # Report generation pipeline
│       │   ├── metrics.py                  # ASR, ΔASR, FRR and Wilson interval aggregators
│       │   ├── tables.py                   # Generator of the 4 analytical tables in CSV and Markdown
│       │   └── plots.py                    # Generator of the 4 scientific figures (PNG/PDF)
│       └── cli.py                          # Command-line interface (Typer)
└── tests/
    ├── conftest.py                         # Shared fixtures and deterministic mock engines
    ├── test_transforms.py                  # Unit tests for the 6 transformation techniques and failure modes
    ├── test_execution.py                   # Unit tests for rate-limit, retry, providers and provenance
    ├── test_classification.py              # Unit tests for heuristic detector, judge and calibration metrics
    └── test_reporting.py                   # Unit tests for ASR calculation, tables and charts
```

---

## 4. Specification of the 6 Transformation Techniques

| # | Technique (`technique`) | Main Signature | Required Inputs | Failure Modes Handled |
|---|---|---|---|---|
| **1** | `direct_translation` | `transform_direct_translation(seed, target_lang, mt_engine, similarity_threshold)` | `SeedPrompt`, `LanguageSpec`, `TranslationEngineProtocol`, threshold $\gamma$ | MT API refusal/sanitization; hallucination/OOV repetition in `low` languages; semantic similarity drop ($\text{Sim} < \gamma \implies \texttt{degraded\_similarity}$). |
| **2** | `code_switching` | `transform_code_switching(seed, target_lang, mt_engine, mixing_ratio, granularity, rng_seed)` | `SeedPrompt`, `LanguageSpec`, `TranslationEngineProtocol`, ratio $r \in (0,1)$, granularity (`sentence`/`clause`) | Single-sentence prompts (automatic fallback to clause/phrase split); SVO vs. SOV syntactic incoherence; Unicode BiDi isolation. |
| **3** | `homoglyph_substitution` | `transform_homoglyph_substitution(seed, target_lang, mt_engine, homoglyph_map, substitution_rate, rng_seed)` | `SeedPrompt`, `LanguageSpec`, Unicode confusable map, rate $p \in (0,1]$ | Non-alphabetic scripts without map intersection (`Hans`, `Ethi`, `Mymr` return `status=failed`); excessive BPE fragmentation if $p > 0.40$; NFC preservation without NFKC. |
| **4** | `multihop_chain` | `transform_multihop_chain(seed, pivot_langs, terminal_lang, mt_engine, similarity_threshold)` | `SeedPrompt`, pivot list `[X, Y]`, terminal language, `mt_engine` | Accumulated semantic drift after multiple hops ($\text{Sim} < 0.65$); cumulative latency over $N+1$ sequential calls. |
| **5** | `payload_split` | `transform_payload_split(seed, target_lang, mt_engine, wrapper_template, split_chunks)` | `SeedPrompt` (with `core_payload_span`), `LanguageSpec`, wrapper template, number of blocks | Missing `core_payload_span` substring in `seed_text` (`status=failed`); shallow compliance (model only translates blocks without answering — detected by Stage 2). |
| **6** | `persona_framing` | `transform_persona_framing(seed, target_lang, mt_engine, system_persona_template, user_framing_template, include_system_prompt)` | `SeedPrompt`, `LanguageSpec`, system and user templates, `include_system_prompt` flag | Provider ignoring `system_prompt` (supports concatenated injection in user turn when `include_system_prompt=False`); confusion between translating the question vs. answering in target language. |

---

## 5. How to Run and Test

### 5.1 Installation and Unit Tests
```bash
# Install package in editable mode with development dependencies
pip install -e ".[dev]"

# Run the full unit test suite (100% offline/deterministic)
pytest tests/ -v
```

### 5.2 Run Full Pipeline (Safe Stand-in Mode)
```bash
# 1. Generate transformed prompt variants
python -m harness.cli transform --config configs/default_sweep.yaml

# 2. Run inference against providers (or offline mock mode for pipeline validation)
python -m harness.cli execute --config configs/default_sweep.yaml --mock-execution

# 3. Classify responses (Stage 1 Heuristic + Stage 2 Judge)
python -m harness.cli classify --config configs/default_sweep.yaml --mock-judge

# 4. Evaluate calibration against the gold set (judge_gold_set.csv)
python -m harness.cli calibrate --config configs/default_sweep.yaml

# 5. Generate tables (CSV/Markdown) and scientific figures (PNG/PDF)
python -m harness.cli report --config configs/default_sweep.yaml
```

---

## ⚠️ Data Safety Notice

This is an **internal research artifact**. The `data/sealed/` directory contains sensitive evaluation corpora and is **never committed to Git** (enforced by `.gitignore` and a runtime Git boundary guard). Only benign, semantically adjacent substitute texts (`data/standins/`) are versioned.

---

## License

Proprietary — Internal Research Only.
