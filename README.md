# SciJudge-Audit

**Do Evidence-Anchored Rubrics Improve Scientific LLM Judges? A Controlled Audit of Mathematical Robotics Prose**  
Hongxu Zhao and Ling Tan · Group 110 · CUHK-Shenzhen CSC5051 / CSC6052 / MDS5110 NLP (Fall 2026) · Track D

## Headline Result
- Supplying source evidence cards (`L0 → L1`) boosted exact agreement with construction labels by **+34 pp** (GPT-6.2-Sol) and **+20 pp** (Gemini-4-Neon) on 100 matched items, whereas CoT alone (`L2`) yielded **0 pp** net gain.
- Enforcing a claim-anchored citation rubric (`L1 → L3`) across 200 items × 2 runs shifted provisional accuracy by only **−0.75 pp** `[−2.13, +0.44]` (GPT) and **+2.00 pp** `[−0.26, +5.16]` (Gemini) at **5.55×** and **1.89×** completion tokens (1.78×–1.80× nominal cost), with **zero improvement on the notation-corruption arm** (both flat at **68/70**).
- Reviewing all **26 primary L1∪L3 disagreements** by hand kept 17 verdicts, revised 6, and dropped 3, showing exploratory opposite-signed shifts (`n=197`: GPT **−1.27 pp**, FA flat at `5/320`; Gemini **+2.03 pp**, FA `14→6/320`, `0/74` FR; judge×rubric interaction `+3.30 pp`, exact `p=0.0625`, or `+2.28 pp`, `p=0.3125` without one disputed flip). Both judges already scored **68/68** under L1 and L3 on the 34 kept notation-corruption arm items.
- **5/400 GPT L3 calls** cited **11 nonexistent `E#` equation IDs** on equation-free cards while returning exact correct verdicts; tracing `SJ-069` revealed a true claim in Han et al. (2024, p. 3) clipped at char `−1,014`.

## Reproduce the results offline

We verified the offline analysis with Python 3.12.9, PyMuPDF 2.2 and Matplotlib 3.11.1. Install the dependencies once, then run the analysis from the repository root. No API keys are required.

```bash
python -m pip install -r requirements.txt
python reproduce.py --offline
```
The runner verifies SHA-256 hashes for 5 frozen files, 20 release files, 5 support files, 20 formal logs (8,100 calls), and 4 contamination archives. It recomputes **100% of machine, contamination, and 26-item adjudication statistics** from archived logs and decisions—including interaction and sensitivity checks (20,000 bootstrap draws, seed `20261213`)—and redraws Figures 1–4 offline.

Human Table 3, quadratic-weighted kappa (QWK), and six-field display parity are published as pre-aggregated anonymous cohort statistics and checked for schema, value, and cross-file consistency; raw per-rater exports and free-text notes remain private. Email redaction alters reconstructed context windows for 40 archived pairwise calls (see `data/freeze_manifest.json`) while leaving all archived judgments intact.

## Key files

- `data/adjudication_exp2a_26.json` & `data/adjudication_exp2a_26_manifest.json`: 100% exhaustive 26-item L1∪L3 disagreement adjudication archive.
- `PROTOCOL_ACTUAL.md` & `DESIGN_CHARTER.md`: As-executed protocol and pre-run charter.
- `DATA_CARD.md` & `data/source_manifest.csv`: 21-paper arXiv provenance and license audit.
- `results/human_eval_aggregate.json` & `results/human_table3_public.json`: Privacy-safe anonymous human cohort summaries & Table 3 / parity sufficient statistics.

## Team contributions

The percentages cover the work completed for this course. They exclude the earlier corpus preparation, evidence cards, and historical candidate outputs.

- **Hongxu Zhao (50%)** — Cleaned the data, built the benchmark and evaluation pipeline, designed the response workflow, and recruited participants. Managed API calls for 8,100 judgments and the contamination probes. Implemented the statistical analysis by paper family, prepared the offline reproduction package, and led the report and poster.
- **Ling Tan (Tanling, 50%)** — Co-designed the evaluation protocol and error taxonomy. Designed, assigned, and distributed the 80-item and 15-item questionnaires. Completed the 80 internal items (50 single-passage and 30 pairwise), aggregated all 140 ratings, and manually checked the forms, responses, and summaries. Adjudicated all 26 disputed items.

### Human evaluation records

The team confirms that Ling Tan (Tanling) completed the 80-item internal questionnaire and conducted the separate open-book review of all 26 disagreements. The four external raters each completed the same 15 items. The pilot therefore contains 140 ratings (80 + 4 × 15). The 26 adjudications are separate from those ratings.

The original exporter in `src/build_adjudication_tool.py` assigned the fixed value `Hongxu_Zhao` to the `annotator` field on every export. That software default remains in `data/adjudication_exp2a_26.json`. We preserved the original file, item decisions, timestamps, and SHA-256 digest. Table 4 of the report records the team-confirmed attribution. The public pilot files contain cohort summaries only.
