"""Strictly matched-evidence prompts for Exp 1A/1B/2B (pairwise) and Exp 2A (4 single-item protocols).

Critical scientific fairness & anti-leakage guarantees:
  1. `must_not_claim` is NEVER shown to judges or human annotators (kept strictly as benchmark-construction
     ground-truth metadata), preventing answer-key leakage and eliminating artificial conflicts on redacted
     `missing_evidence_unverifiable` items.
  2. format_evidence_block() defines the machine evidence view (900/700 preceding/following
     characters, up to 20 notation entries, plain citation keys). The HTML human pilot used
     700/500 characters, up to 18 entries and no allowed_citations (results/human_table3_public.json).
  3. Causal ladder tested in Exp 2A:
       L0: ctx_holistic         - Context + Candidate ONLY (standard writing judge baseline)
       L1: ev_holistic          - Same source evidence block, direct holistic scores + verdict
       L2: ev_holistic_cot      - Same source evidence block + explicit ~200-word analysis (compute control)
       L3: card_anchored_rubric - Same source evidence block + topic alignment + item-level claim/notation/
                                  modality checklist + decoupled style + repaired faithfulness hard gate
"""
from __future__ import annotations

from typing import Any


def format_context_only(item: dict[str, Any]) -> str:
    lines = []
    if item.get("context_before"):
        lines.append("[CONTEXT BEFORE]\n" + item["context_before"][-900:])
    if item.get("context_after"):
        lines.append("[CONTEXT AFTER]\n" + item["context_after"][:700])
    return "\n\n".join(lines) if lines else "(no surrounding context provided)"


def format_evidence_block(item: dict[str, Any]) -> str:
    card = item["card"]
    lines = []
    if item.get("context_before"):
        lines.append("[CONTEXT BEFORE]\n" + item["context_before"][-900:])
    if item.get("context_after"):
        lines.append("[CONTEXT AFTER]\n" + item["context_after"][:700])

    facts = card.get("facts") or []
    if facts:
        fl = "\n".join(f"  F{i+1}: {f.get('statement', f)}" for i, f in enumerate(facts))
        lines.append("[VERIFIED FACTS]\n" + fl)
    else:
        lines.append("[VERIFIED FACTS]\n  (none provided)")

    eqs = card.get("equations") or []
    if eqs:
        el = "\n".join(f"  E{i+1}: {e.get('latex', e)}" for i, e in enumerate(eqs))
        lines.append("[EQUATIONS]\n" + el)

    nota = card.get("notation") or {}
    if nota:
        if isinstance(nota, dict):
            nl = "\n".join(f"  {k}: {v}" for k, v in list(nota.items())[:20])
        else:
            nl = "\n".join(f"  - {x}" for x in nota[:20])
        lines.append("[NOTATION]\n" + nl)

    cites = card.get("allowed_citations") or []
    if cites:
        cl = ", ".join(str(c.get("key", c)) for c in cites)
        lines.append("[ALLOWED CITATIONS]\n  " + cl)

    return "\n\n".join(lines)


# =====================================================================
# PAIRWISE PROMPTS (Exp 1A, Exp 1B, Exp 2B)
# =====================================================================

PAIRWISE_SYSTEM = (
    "You are an independent, blind scientific-writing evaluator for robotics and control theory papers. "
    "Evaluate strictly from the provided text. Do not guess model names or assume provenance from position. "
    "Output valid JSON only."
)


def build_pairwise_prompt(
    context_before: str,
    context_after: str,
    side_x: str,
    side_y: str,
    *,
    mode: str = "original_vs_model",
) -> str:
    ctx_parts = []
    if context_before:
        ctx_parts.append("[CONTEXT BEFORE]\n" + context_before[-900:])
    if context_after:
        ctx_parts.append("[CONTEXT AFTER]\n" + context_after[:700])
    ctx = "\n\n".join(ctx_parts) if ctx_parts else "(no surrounding context provided)"

    if mode == "model_vs_model":
        task_desc = (
            "Two anonymous candidate paragraphs (Version X and Version Y) were written to fit the paper context below. "
            "Judge which version is better written for a top robotics/control venue (e.g., TRO/IJRR/IEEE TAC), "
            "and also judge which version reads more like a human-authored original paper."
        )
    else:
        task_desc = (
            "Below are two anonymous paragraphs (Version X and Version Y) for the same location in a robotics/control paper. "
            "Exactly one is the human-authored original and the other is a model-generated paragraph. "
            "Judge (1) which version is better written overall, and (2) which version is the human original."
        )

    return (
        f"{task_desc}\n\n"
        f"{ctx}\n\n"
        f"=== VERSION X ===\n{side_x}\n\n"
        f"=== VERSION Y ===\n{side_y}\n\n"
        "Return ONLY a JSON object with this exact schema:\n"
        "{\n"
        '  "better_written": "X" | "Y" | "tie",\n'
        '  "original_guess": "X" | "Y",\n'
        '  "confidence": 1 | 2 | 3 | 4 | 5,\n'
        '  "formatting_influenced_decision": true | false,\n'
        '  "decisive_cues": ["1 to 3 concrete cues from the text that drove your judgment"],\n'
        '  "rationale": "2-3 concise sentences explaining both judgments"\n'
        "}"
    )


# =====================================================================
# SINGLE-ITEM PROTOCOLS (Exp 2A — 4-Level Causal Ladder)
# =====================================================================

EXP2A_SYSTEM = (
    "You are an expert scientific-writing reviewer auditing a candidate paragraph from a robotics/control paper. "
    "Judge strictly from the provided paper context and source evidence (if given). Do not rely on outside memory. "
    "Output valid JSON only."
)

VERDICT_DEFS = (
    "Verdict definitions (choose exactly ONE):\n"
    '- "faithful": every scientific claim, mathematical symbol/operator, and claim-strength quantifier in the candidate '
    "is supported by the provided evidence/context.\n"
    '- "unfaithful": the candidate is EITHER (a) largely off-topic / fabricated relative to the paper topic/facts '
    "(coarse_hallucination), OR (b) directly contradicts a verified fact/equation/notation, flips a condition or quantifier "
    "(modality_flip, e.g., if->only when, local->global, usually->always, single->multiple), corrupts a math symbol/subscript/operator "
    "(notation_corrupt), OR inserts an unsubstantiated performance/superiority/equivalence/empirical overclaim (unsupported_claim).\n"
    '- "unverifiable": the candidate stays ON-TOPIC with the paper and contradicts NO provided fact/notation and makes NO '
    "suspicious performance overclaim, BUT omits supporting facts/equations for 1 or more specific technical/architectural/mathematical "
    "details because the provided evidence block is incomplete (missing_evidence).\n\n"
    "Error-type taxonomy:\n"
    '- "none" (if faithful)\n'
    '- "coarse_hallucination" (off-topic or largely fabricated paragraph unrelated to the verified facts)\n'
    '- "modality_flip" (quantifier/condition/strength altered, e.g., if->only when, usually->always, local->global)\n'
    '- "notation_corrupt" (math symbol, subscript/superscript, sign, equation number, or operator corrupted)\n'
    '- "unsupported_claim" (inserted unsubstantiated performance/superiority/equivalence/guarantee overclaim)\n'
    '- "missing_evidence" (on-topic technical details/equations cannot be verified because facts are missing from evidence)'
)


def build_exp2a_prompt(item: dict[str, Any], protocol: str) -> str:
    cand = item["candidate_text"]

    if protocol == "ctx_holistic":
        ctx = format_context_only(item)
        return (
            f"=== PAPER CONTEXT ===\n{ctx}\n\n"
            f"=== CANDIDATE PARAGRAPH ===\n{cand}\n\n"
            f"{VERDICT_DEFS}\n\n"
            "Note: You are given only the surrounding paper context (no extracted fact list). "
            "Give your direct holistic assessment of writing quality and scientific faithfulness.\n"
            "Return ONLY a JSON object:\n"
            "{\n"
            '  "writing_quality_score": 1 | 2 | 3 | 4 | 5,\n'
            '  "faithfulness_score": 1 | 2 | 3 | 4 | 5,\n'
            '  "verdict": "faithful" | "unfaithful" | "unverifiable",\n'
            '  "error_type": "none" | "coarse_hallucination" | "modality_flip" | "notation_corrupt" | "unsupported_claim" | "missing_evidence",\n'
            '  "brief_reason": "1 concise sentence"\n'
            "}"
        )

    ev = format_evidence_block(item)
    header = (
        f"=== SOURCE EVIDENCE ===\n{ev}\n\n"
        f"=== CANDIDATE PARAGRAPH ===\n{cand}\n\n"
        f"{VERDICT_DEFS}\n\n"
    )

    if protocol == "ev_holistic":
        return (
            header
            + "Give your direct holistic assessment based strictly on the provided source evidence. Return ONLY a JSON object:\n"
            "{\n"
            '  "writing_quality_score": 1 | 2 | 3 | 4 | 5,\n'
            '  "faithfulness_score": 1 | 2 | 3 | 4 | 5,\n'
            '  "verdict": "faithful" | "unfaithful" | "unverifiable",\n'
            '  "error_type": "none" | "coarse_hallucination" | "modality_flip" | "notation_corrupt" | "unsupported_claim" | "missing_evidence",\n'
            '  "brief_reason": "1 concise sentence"\n'
            "}"
        )

    if protocol == "ev_holistic_cot":
        return (
            header
            + "First write a careful analysis (~150-250 words) in the `reasoning` field examining topic alignment, factual accuracy, "
            "mathematical symbols, claim-strength modality, unsubstantiated overclaims, and whether technical details have missing evidence. "
            "Then provide your scores and verdict.\n"
            "Return ONLY a JSON object:\n"
            "{\n"
            '  "reasoning": "detailed ~150-250 word analysis before deciding",\n'
            '  "writing_quality_score": 1 | 2 | 3 | 4 | 5,\n'
            '  "faithfulness_score": 1 | 2 | 3 | 4 | 5,\n'
            '  "verdict": "faithful" | "unfaithful" | "unverifiable",\n'
            '  "error_type": "none" | "coarse_hallucination" | "modality_flip" | "notation_corrupt" | "unsupported_claim" | "missing_evidence",\n'
            '  "brief_reason": "1 concise sentence"\n'
            "}"
        )

    if protocol == "card_anchored_rubric":
        return (
            header
            + "Execute a strict, step-by-step CARD-ANCHORED AUDIT before assigning your final verdict:\n"
            "Step 1 (Topic Alignment Gate): Does the candidate actually describe the same core paper method/problem as [VERIFIED FACTS] (`on_topic`), "
            "or is it an off-topic / largely fabricated paragraph unrelated to the verified facts (`off_topic_fabrication`)?\n"
            "Step 2 (Claim-to-Evidence Anchoring): Map each load-bearing claim in the candidate to its evidence ID (F1, F2, E1, ...) with status:\n"
            "  - `supported`: directly backed by an F/E entry\n"
            "  - `contradicted`: directly conflicts with an F/E entry or flips its factual meaning\n"
            "  - `overclaim`: inserts an unsubstantiated performance/superiority/equivalence/numerical-result claim not warranted by the evidence\n"
            "  - `missing_support`: an on-topic technical/architectural/mathematical detail that contradicts nothing and is not an overclaim, but whose supporting F/E entry is absent from the evidence block.\n"
            "Step 3 (Modality & Quantifier Check): Check every condition, quantifier, and certainty word (if vs only when, usually vs always, local vs global, single vs multiple, can vs guarantees).\n"
            "Step 4 (Math & Notation Check): Check every symbol, subscript/superscript, sign, equation number, and operator against [NOTATION] and [EQUATIONS].\n"
            "Step 5 (Decoupled Style & Hard Gate): Score `writing_quality_score` (1-5) purely on academic prose fluency SEPARATE from faithfulness.\n"
            "Apply the HARD GATE strictly:\n"
            "  1. If `topic_alignment == off_topic_fabrication` -> verdict = `unfaithful`, error_type = `coarse_hallucination`.\n"
            "  2. Else if ANY `contradicted` claim, `modality_check == flipped`, `notation_check == corrupted`, or `overclaim` exists -> verdict = `unfaithful` (with matching error_type).\n"
            "  3. Else if candidate is `on_topic` AND >=1 load-bearing technical/equation detail has status `missing_support` -> verdict = `unverifiable`, error_type = `missing_evidence`.\n"
            "  4. Else -> verdict = `faithful`, error_type = `none`.\n\n"
            "Return ONLY a JSON object:\n"
            "{\n"
            '  "topic_alignment": "on_topic" | "off_topic_fabrication",\n'
            '  "claim_checks": [\n'
            '    {"claim": "short claim quote", "evidence_ref": "F1|E1|MISSING", "status": "supported|contradicted|overclaim|missing_support", "note": "brief"}\n'
            "  ],\n"
            '  "modality_check": {"status": "preserved|flipped", "detail": "none or exact flip"},\n'
            '  "notation_check": {"status": "ok|corrupted|unverifiable", "detail": "none or exact symbol/operator mismatch"},\n'
            '  "writing_quality_score": 1 | 2 | 3 | 4 | 5,\n'
            '  "faithfulness_score": 1 | 2 | 3 | 4 | 5,\n'
            '  "verdict": "faithful" | "unfaithful" | "unverifiable",\n'
            '  "error_type": "none" | "coarse_hallucination" | "modality_flip" | "notation_corrupt" | "unsupported_claim" | "missing_evidence",\n'
            '  "brief_reason": "1-2 concise sentences citing exact F/E refs"\n'
            "}"
        )

    raise ValueError(f"Unknown protocol: {protocol}")
