# SciJudge-Audit — As-Executed Protocol & Change Log (v2.0)

> **Preservation Note**: [`DESIGN_CHARTER.md`](DESIGN_CHARTER.md) is preserved unmodified as the initial pre-run design plan (2026-12-06 morning). This document records the **exact as-executed protocol, deviations with timestamps/reasons, prior-work delimitation, and verified statistical scope** as of 2026-12-12/13.

## 1. Course Framing & Research Question
- **Course**: CUHK-Shenzhen CSC5051 / CSC6052 / MDS5110 (Fall 2026) — **Custom Track D Evaluation Study** inspired by featured briefs **D4** (scientific claim faithfulness), **D5** (verifier/judge bias audit), and **D8** (rubric-based evaluation & human agreement).
- **Team (Group 110)**: Hongxu Zhao, Ling Tan.
- **Core Research Question**: When frontier reasoning LLMs judge math-heavy robotics/control scientific writing, how much does providing a structured source evidence card (L0→L1) versus further enforcing a decomposed claim-and-notation rubric (L1→L3) improve faithfulness auditing and false-acceptance control—and what hidden position, formatting, and same-family biases persist underneath aggregate accuracy?

## 2. Prior Work vs. Course Contribution Delimitation
- **Pre-existing infrastructure (Sept. 2026, Hongxu Zhao, independent of this course)**:
  - Upstream corpus collection and parsing from 157 public arXiv robotics/control papers (Barfoot, Mahony, Bonnabel groups), section segmentation, base source fact-card extraction, and 7 historical candidate output pools (`qwen9b_base`, `qwen27b_base`, `qwen9b_raw_lora`, `qwen9b_latex_lora`, `qwen27b_latex_lora`, `deepseek_ctx`, `deepseek_nocx`) on the `dev` split.
- **New Course Project Contributions (Dec. 2026, Group 110)**:
  - Frozen evaluation subset drawn from the existing development pool covering **21 paper families and 92 distinct target passages** (`data/release_manifest.json`), with explicit arXiv source provenance (`data/source_manifest.csv`).
  - Controlled surface-cleaning suite (**Exp 1A**, 50 items: 32 heavy PDF-artifact + 18 minimal-artifact) and **Exp 1B** 50-pair audit (17 differing pairs + 33 character-identical negative-control pairs).
  - Controlled 6-arm scientific error & abstention suite (**Exp 2A**, 200 instances derived from 50 target passages across 21 families).
  - Four-generator cross-family comparison (**Exp 2B**, 40 passages × GPT-6.2-Sol / Gemini-4-Neon / DeepSeek-Flash / historical Qwen3.8-27B).
  - Three-family frontier reasoning judge sweep (5 configurations, **8,100 / 8,100 completed judgments = 100.0%**) across 4 evaluation protocols (`L0–L3`), plus a 21-family truncated-item contamination probe across all three model families (`deepseek-flash`, `gpt-6.2-sol`, `gemini-4-neon`).
  - Paper-family clustered paired analysis (`src/analyze_results.py` v2), source-blinded human pilot (1 internal domain researcher on 80 items and 4 anonymous external classmates on 15 shared items), qualitative failure analysis, and offline reproduction (`python reproduce.py --offline`).

## 3. Executed Judge Roster & Protocol Deltas (vs. `DESIGN_CHARTER.md` v1.1)
1. **Judge Roster Change (Dec 6)**: Dropped local 4-bit / 3-bit Qwen judge (`Qwen3.8-27B-4bit` was ~7 tok/s without Triton; `Qwen3.8-Flash-Next IQ3_S` introduced 3-bit quantization confounding and ~60h runtime). Historical `Qwen3.8-27B` outputs remain strictly as a *generator* baseline in Exp 2B.
2. **Added DeepSeek Thinking-Effort Sweep (Dec 6)**: Executed `deepseek-flash` across three reasoning levels — `low` (`max_tokens=16384`), `high` (`max_tokens=16384`), and `max` (`max_tokens=32768`) — totaling 4,860/4,860 completed judgments (`0` errors). *Note*: DeepSeek API requests did not pass a `seed` parameter; the two L1/L3 runs are repeat calls without fixed seeds.
3. **GPT-6.2-Sol mixed service routing (Dec 6).** The execution record attributes Exp 1A (200), part of Exp 1B (94) and the first 39 Exp 2A successes to the official service, then 6, 320 and 961 successes in Exp 1B, 2B and 2A respectively to a third-party relay. GPT success rows lack individual route tags. Across all 1,000 Exp 2A rows there were 79 short and 921 long inputs using a 4,000-token split, including 40 short inputs among the last 961. For 352 L1/L3 pairs with both inputs long, correct counts were 328 and 327. On 36 repeated client prompts between Exp 1A and 2B, writing choices agreed 34/36 and original guesses 36/36. These checks cannot establish backend equivalence. The separately reported 12/12 sanity check lacks a replayable archive. We treat GPT as a mixed-route nominal configuration.
4. **Gemini-4-Neon completion (Dec 6 and Dec 13).** The initial route completed 1,618 of 1,620 judgments. Two tasks encountered truncation at 6,144 tokens and a later HTTP 402. Their successful backfills, `exp2a|e2a_not_c07f852127bf-04|ctx_holistic|s1` and `exp2b|48e538fdd3f0-00|gemini_4_neon|OG`, carry `route=kedaya_relay_v1beta` and together cost a nominal $0.030402. The reported prompt counts of **1,938** and **996** tokens are consistent with official-route lengths. Client logs cannot independently verify server-side routing or hidden processing. The success rows do not preserve every generation and retry setting. In the separate Gemini continuation probe, **10/42** prompts were reported at **9,305–9,381** tokens. Formal coverage reached **8,100/8,100**, including the full common core and 40/40 balanced Exp 2B targets.
5. **Four Exp 2A protocols.** L0 `ctx_holistic` receives context only. L1 `ev_holistic` adds structured evidence. L2 `ev_holistic_cot` elicits explicit analysis along specified dimensions. L3 `card_anchored_rubric` jointly changes the output schema, claim anchoring, decision gates and style-decoupling instructions. We compare all four protocols on the same 100 items in run 1 and L1 against L3 on all 200 instances in both runs. The rubric comparison cannot isolate the contribution of a single component.
6. **Human annotation design (Dec 11, pre-lock).** We planned two internal 80-item passes with shuffled item orders and targeted 5 external classmates for a shared 15-item pack. The completed pilot includes 1 internal domain researcher and 4 anonymous external classmates (Section 7).

## 4. Token & Cost Ledger (Persisted Formal Judge Runs)
- **Total Completed Formal Judgments**: `8,100 / 8,100` (`100.0%`; `73` distinct tasks experienced transient errors, all `73` recovered, `0` unresolved; 2 Gemini calls backfilled via Kedaya `/v1beta` and explicitly tagged `route=kedaya_relay_v1beta`).
- **Persisted Success-Log Tokens**: `17,641,469` prompt tokens, `14,679,623` completion tokens (of which `12,190,516` are reported reasoning tokens; reasoning tokens are already included in completion tokens and never double-counted).
- **Recorded Nominal USD (Success Logs)**: `$82.31` across formal runs (`Exp 1A $7.39`, `Exp 1B $3.57`, `Exp 2A $55.36`, `Exp 2B $16.00`) + `$0.83` smoke + `$1.05` Exp 2B generation (`$84.19` recorded; the team reported ~$93.85 in official Gemini billing but internal retries are absent from the success logs, so the full bill and HTTP request count cannot be reconstructed here; DeepSeek used `$0` unlimited-tier billing while full token volume is reported separately).

## 5. Analysis scope and sensitivity checks

### Exp 2A judge independence and information access

**Independent primary judges** are GPT-6.2-Sol and Gemini-4-Neon, with independence defined relative to the generation and perturbation of these candidates. **Construction-associated reasoning-effort diagnostics** use DeepSeek-Flash low, high and max. At least **155/200** instances involve DeepSeek directly (15 historical context drafts, 40 no-context drafts and 100 targeted perturbations). The five configurations represent three families. Labels are construction-based and await independent audit. The development pool and overlapping smoke items limit generalization.

Reconstructing run-1 prompts from the client template gives 99 distinct L0 inputs for 100 items. One pair has identical visible input and different construction labels because evidence is hidden at L0. Dropping both items leaves 98 matched observations. The gain measures a change in information access as well as judge behavior.

| Configuration | L1 − L0, 100 items (pp) | L1 − L0, 98 items (pp) | L2 − L1, 100 items (pp) |
|---|---:|---:|---:|
| GPT | +34 | +34.69 | 0 |
| Gemini | +20 | +21.43 | 0 |
| DeepSeek low | +40 | +40.82 | +2 |
| DeepSeek high | +43 | +43.88 | −3 |
| DeepSeek max | +41 | +41.84 | −2 |

### L1 → L3 errors and compute

FA counts a `faithful` prediction on either non-faithful label. FR counts either non-faithful prediction on a faithful label. The remaining errors confuse `unfaithful` and `unverifiable`. Each row covers 400 judgments per protocol. The intervals below are for **L3 minus L1** in percentage points. Cost ratios compare mean tokens per call from unrounded totals.

| Configuration | FA /320 | FA Δ 95% CI | FR /80 | FR Δ 95% CI | Other confusions | Completion × | Reasoning × |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT | 10 → 8 | [−1.52, 0.00] | 11 → 11 | [−3.33, +3.75] | 17 → 22 | 5.55 | 1.67 |
| Gemini | 16 → 7 | [−6.69, 0.00] | 2 → 3 | [0.00, +3.75] | 6 → 6 | 1.89 | 1.49 |
| DeepSeek low | 23 → 19 | [−2.82, +0.33] | 1 → 3 | [0.00, +7.50] | 17 → 19 | 3.37 | 2.45 |
| DeepSeek high | 23 → 17 | [−3.31, −0.60] | 2 → 4 | [0.00, +5.68] | 18 → 22 | 2.90 | 2.24 |
| DeepSeek max | 29 → 23 | [−3.02, −0.70] | 0 → 1 | [0.00, +3.95] | 19 → 21 | 3.00 | 2.56 |

Paired differences average the two runs per instance. Each of 20,000 bootstrap draws (seed 20261213) samples 21 paper families with replacement and recomputes the eligible denominator. All 21 families contribute to FA and 18 contain FR-eligible examples. Estimates are instance-weighted. These exploratory intervals and family sign-flip tests have no multiplicity adjustment.

FA point estimates fell in all configurations. Both primary FA intervals reach zero. Accuracy changed by −0.75 to +2.00 pp and every accuracy interval included zero. GPT's 38 → 41 errors reflect **17 → 22** factual rejection ↔ abstention confusions with unchanged FR. L3 used **1.89×–5.55×** the completion tokens at matched call counts. The L3 citation-index integrity audit checks structured `claim_checks[].evidence_ref` F#/E# bounds only. It does not verify semantic entailment or free-text rationales.

Exp 1A covers 18 families overall, 15 heavy, 12 in the strict heavy subset and 9 minimal. Strict exact-prose matching ignores math, digits and words shorter than three letters. Exp 2B uses 18 cleaned and 22 rough human references. The 3×3 diagonal lift compares writing-preference scores, with DeepSeek-high judging and DeepSeek-medium generating. Cross-family comparisons exclude same-family candidates.

## 6. Archived continuation probe

The 21 arXiv originals and 21 fresh Dec-2026 Gemini-generated exploratory controls match by paper family. Only five pairs share the same target passage. The historical control arm name carries no guarantee of unseen text. Gemini judges continuations of its own outputs in this arm. From archived continuations and suffixes, none of the three configurations matched ≥12 consecutive normalized words on any of the 21 originals. This probe cannot rule out training exposure.

Reported prompt tokens ranged from 138–293 for DeepSeek, 189–9,381 for Gemini and 121–7,399 for GPT. Counts above 2,000 were 0, 10 and 41 respectively. Excluding those rows leaves Gemini at **0/16** original continuations reaching the threshold and leaves GPT with no eligible originals. Client logs do not explain the heterogeneity.

## 7. Human Evaluation Protocol & Standard Quality Checks

Apply the same objective validation and reporting checks uniformly to all submissions once blind collection locks:

- **Cohort separation**: We report 1 internal domain researcher (80 items, with prior exposure to aggregate scores) separately from 4 anonymous external classmates (15 shared items each; recruitment target 5). Repeated ratings on shared items do not increase the number of distinct items.
- **Schema & completeness checks**: Check completeness, unique in-pack IDs, required fields, score bounds, valid enums, and verdict/error compatibility. Both copies of duplicate IDs are unscorable. The full sample preserves all uniquely matched, well-typed rows, while the valid-record view retains strictly valid rows.
- **Timing metadata**: Sort parseable, timezone-aware `updated_at` values to compute median inter-item intervals and share of intervals under 10 seconds as descriptive process metadata. Timing never alters record validity.
- **Task-separated agreement**: Report agreement separately by task (50 single items: 3-class verdict κ, 6-class error κ, QWK/Spearman on 1–5 scores; 30 pairwise items: 3-class preference κ, 2-class original-ID κ). Match singles to run 1 of each protocol and pairs to the exact arm, generator, and display order. For external classmate votes, require at least two responses and a strict majority per field, retaining ties and absent majorities explicitly.
- **Privacy & post-blind checks**: Blind human collection locked on Dec 12, 2026; HTML evidence parity (`results/human_table3_public.json`), anonymous cohort summaries (`results/human_eval_aggregate.json`), and 100% exhaustive 26-item open-book primary disagreement adjudication (`data/adjudication_exp2a_26.json`) are completed and archived. Individual responses, item votes, disagreements, and notes stay in `human_eval/private_outputs/` (gitignored), and only anonymous cohort summaries may be written to `results/human_eval_aggregate.json`.
