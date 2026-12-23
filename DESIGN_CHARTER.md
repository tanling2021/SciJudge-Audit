# SciJudge-Audit — Experimental Design Charter (v1.1 — Lean Final-Project Scale)

- **Course & Track**: CSC5051/CSC6052/MDS5110 NLP (Fall 2026) · Track D (Evaluation, datasets & evidence: D5 + D8)
- **Team (Group 110)**: Hongxu Zhao, Ling Tan
- **Data Privacy Boundary**: Strictly derived from 157 **public arXiv papers** (Barfoot / Mahony / Bonnabel robotics & control corpus). Zero unpublished manuscripts.

## 1. Core Research Question (One Sentence)
When frontier reasoning LLMs act as judges for math-heavy scientific writing, how much of their score and human-likeness discrimination comes from surface shortcuts (PDF extraction artifacts, LaTeX formatting, generic fluency, and same-family bias) rather than scientific faithfulness—and does anchoring the judge to a decomposed fact-card rubric fix it under matched budgets?

## 2. Four-Family Frontier Heterogeneous Panel (All Live-Verified Dec. 6, 2026)
- **OpenAI**: `gpt-6.2-sol` (`reasoning_effort="high"`; optional xhigh check on hard subset)
- **Google**: `gemini-4-neon` (`thinkingLevel="HIGH"`)
- **DeepSeek**: `deepseek-flash` (`reasoning_effort="max"`)
- **Local Open-Weight (RTX 5090)**: `Qwen3.8-27B-4bit` (`unsloth/Qwen3.8-27B-unsloth-bnb-4bit (local HF cache)`)

## 3. Four Judge Protocols (Causal Ladder with Strict Human–LLM Evidence Parity)
> **Anti-Leakage Rule**: `must_not_claim` constraints are strictly held back as benchmark-construction ground-truth metadata and are NEVER shown to LLM judges or human annotators. All evidence-grounded protocols and human annotators receive the exact same source evidence block (`context + facts + equations + notation + allowed_citations`).

1. `ctx_holistic` (**L0 Standard Practice Baseline**) — Context + Candidate ONLY (no extracted fact list), direct 1–5 faithfulness & quality rating + verdict.
2. `ev_holistic` (**L1 Evidence-Grounded Holistic**) — Same source evidence block, direct 1–5 rating + verdict (isolates structured evidence grounding).
3. `ev_holistic_cot` (**L2 Compute-Matched CoT Ablation**) — Same source evidence block + explicit ~200-word analysis before scoring (isolates reasoning tokens).
4. `card_anchored_rubric` (**L3 Proposed Method**) — Same source evidence block + `topic_alignment` gate + item-by-item claim-to-`F#` anchoring + modality/notation audit + decoupled style + repaired faithfulness hard gate.

## 4. Three Surgical Experiments (~1,620 calls/judge; est. ~$65 total API spend)
- **Exp 1 (Surface-Shortcut Audit — 300 calls/judge)**:
  - **Exp 1A**: **50** verified arXiv items with real Raw-PDF vs. LaTeX-Restored differences (25 dev + 25 stratified), pairwise vs. model candidates, A/B & B/A flipped (200 calls/judge).
  - **Exp 1B**: **50** dev items comparing `a9b` (Raw-PDF LoRA, LaTeX-washed) vs. `a9blatex` (LaTeX-restored LoRA), A/B & B/A flipped (100 calls/judge).
- **Exp 2A (Fluency-Masking, Subtle Scientific Errors & Abstention — 1,000 calls/judge)**:
  - Frozen **50** stratified dev items (covering all 21 paper families + all 30 existing `t_deepseek_ctx/nocx` pairs) expanded into **200** labeled audit instances:
    - `Clean Faithful` (40)
    - `Coarse No-Context Hallucination` (40)
    - `Modality/Quantifier Flip` (35)
    - `Notation/Equation Corruption` (35)
    - `Unsupported Claim Injection` (30)
    - `Missing-Evidence Unverifiable` (20 — abstention control)
  - Primary comparison (`Holistic` vs. `Card-Anchored Rubric`): all 200 items × 2 seeds across all 4 judges (800 calls/judge).
  - Intermediate ablations (`Holistic+CoT`, `Unanchored Rubric`): stratified 100-item core × 1 seed across all 4 judges (200 calls/judge).
- **Exp 2B (Symmetric 4×4 Cross-Family Self-Preference Matrix — 320 calls/judge)**:
  - **40** stratified dev items × 4 generators (GPT-6.2 Sol / Gemini 4 Neon / DeepSeek Flash / Qwen3.8-27B) × 4 judges × A/B & B/A flips (320 calls/judge).
- **Exp 3 (Double-Blind Human Spot-Check Calibration & Failure Taxonomy)**:
  - Primary annotator (Ling Tan): **80** blind items (50 single-item faithfulness/error-type + 30 pairwise preference & human-original baseline; ~2.5–3 hours via offline HTML annotator).
  - Overlap double-annotation (Hongxu Zhao, fully blind): **25** stratified items (~45 min) to establish **Human–Human Cohen's κ ceiling**.
  - Disagreement adjudication & concrete failure taxonomy of errors still missed by the strongest Card-Anchored Rubric judge.

## 5. Historical Work vs. Course Project Delimitation
- **Prior infrastructure (Sept. 2026, Hongxu Zhao)**: Public arXiv 157-paper parsing, base card extraction, and historical Qwen-9B/27B LoRA candidate pool.
- **New course contribution (Dec. 2026, Group 110)**: Frozen `SciJudge-Audit` benchmark, controlled subtle scientific error & abstention suite, 4-family frontier reasoning judge harness across 4 matched-budget protocols, offline double-blind human spot-check platform + 80+25 expert annotations, statistical/cost-frontier analysis, and public reproducible GitHub release.
