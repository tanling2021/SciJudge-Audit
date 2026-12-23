"""Rigorous paper-family-clustered statistical analysis engine for SciJudge-Audit (v2).

Implements all red-team methodological & statistical corrections:
  - Paired differences averaged within target/instance, then clustered Bootstrap by paper family (20,000 resamples, seed=20261213)
  - Exact two-sided paper-family sign-flip permutation p-values for paired comparisons
  - Exp 1A: all (50), heavy (32), minimal_control (18), AND strict exact-prose subset (20); both orig_id & writing flip rates
  - Exp 1B: full (50), 17 differing pairs vs 33 character-identical negative-control pairs (forced X-pick bias)
  - Exp 2A:
      * Matched four-protocol core (run 1) and sensitivity to conflicting labels on identical L0 prompts
      * Full 200x2 paired L1 vs L3 (accuracy, Macro-F1, kappa, per-run spread, FA/FR, error types, token ratios)
      * clean_faithful source split (cleaned_human vs historical deepseek_ctx)
      * 7-passage exact-paragraph paired redaction check
      * Fluency-faithfulness dissociation (L0 & L3 writing_quality vs faithfulness scores)
      * DeepSeek reasoning-effort comparison (low/high/max paired CIs + per-run breakdown + mean reasoning tokens)
      * L3 citation-index integrity audit (empty lists, out-of-range F#/E# citations, deterministic gate agreement)
      * GPT mixed-route prompt-token strata & 352 long-input-only sensitivity check
  - Exp 2B:
      * Cross-family vs same-family (diagonal) split
      * X vs Y position-bias breakdown (orig_id_acc & writing win rate, all & cross-family-only)
      * Balanced 3x3 within-item diagonal-minus-off-diagonal self-preference estimator + family-clustered CI
      * 36-prompt natural duplicate overlap between Exp 1A and Exp 2B (cross-route & test-retest stability)
  - Global completion, error, token, and cost ledger (no silent JSON skips).

Outputs:
  results/summary_metrics_v2.json
  results/summary_metrics.json (symlinked/mirrored copy of v2 for downstream scripts)
"""
from __future__ import annotations

import json
import math
import pathlib
import random
import re
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any

if __package__:
    from .judge_prompts import build_exp2a_prompt
else:
    from judge_prompts import build_exp2a_prompt

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

BOOT_N = 20000
BOOT_SEED = 20261213
VERDICT_LABELS = ["faithful", "unfaithful", "unverifiable"]

RE_PROSE_STRIP_CMD = re.compile(r"\\[a-zA-Z]+")
RE_PROSE_STRIP_MATH = re.compile(r"\$[^$]*\$")
RE_WORD3 = re.compile(r"[a-zA-Z]{3,}")
RE_FE_REF = re.compile(r"\b([FE])(\d+)\b")


def load_jsonl_strict(p: pathlib.Path) -> tuple[list[dict[str, Any]], int]:
    if not p.exists():
        return [], 0
    rows, bad = [], 0
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            bad += 1
    return rows, bad


def split_ok_err(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ok_by_id: dict[str, dict[str, Any]] = {}
    errs: list[dict[str, Any]] = []
    for r in rows:
        if r.get("status") == "ok" and r.get("call_id"):
            ok_by_id[r["call_id"]] = r
        else:
            errs.append(r)
    return list(ok_by_id.values()), errs


def prose_words(text: str) -> list[str]:
    s = RE_PROSE_STRIP_MATH.sub(" ", text or "")
    s = RE_PROSE_STRIP_CMD.sub(" ", s)
    return [w.lower() for w in RE_WORD3.findall(s)]


def cohens_kappa(y1: list[str], y2: list[str]) -> float | None:
    assert len(y1) == len(y2)
    n = len(y1)
    if n == 0:
        return None
    labels = sorted(set(y1) | set(y2))
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    c1, c2 = Counter(y1), Counter(y2)
    pe = sum((c1[l] / n) * (c2[l] / n) for l in labels)
    if abs(1.0 - pe) < 1e-12:
        return None  # degenerate marginal distribution
    return (po - pe) / (1.0 - pe)


def macro_f1(y_true: list[str], y_pred: list[str], labels: list[str] = VERDICT_LABELS) -> float:
    f1s = []
    for l in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == l and b == l)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != l and b == l)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == l and b != l)
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return sum(f1s) / len(f1s)


def cluster_bootstrap_mean(
    unit_values_by_family: dict[str, list[float]],
    n_boot: int = BOOT_N,
    seed: int = BOOT_SEED,
) -> tuple[float, float, float]:
    """Paper-family cluster bootstrap for mean of unit-level observations (preserves family weights)."""
    fams = sorted(unit_values_by_family.keys())
    all_vals = [v for f in fams for v in unit_values_by_family[f]]
    if not all_vals:
        return (float("nan"), float("nan"), float("nan"))
    pt = sum(all_vals) / len(all_vals)
    if len(fams) == 1:
        return (pt, pt, pt)
    fam_sums = [(sum(unit_values_by_family[f]), len(unit_values_by_family[f])) for f in fams]
    k = len(fams)
    rng = random.Random(seed)
    boots = []
    # Conditional FA/FR rates retain all families in the draw, including families
    # with zero eligible items. Redraw only if the entire denominator is zero.
    while len(boots) < n_boot:
        s, n = 0.0, 0
        for _ in range(k):
            fs, fn = fam_sums[rng.randrange(k)]
            s += fs
            n += fn
        if n:
            boots.append(s / n)
    boots.sort()
    return (pt, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)])


def family_sign_flip_p(unit_deltas_by_family: dict[str, list[float]], seed: int = BOOT_SEED) -> float | None:
    """Two-sided sign-flip permutation p-value at paper-family level (exact if <= 16 non-zero families)."""
    fam_sums = [sum(vs) for vs in unit_deltas_by_family.values() if abs(sum(vs)) > 1e-12]
    m = len(fam_sums)
    if m == 0:
        return 1.0
    obs = abs(sum(fam_sums))
    if m <= 16:
        ge = 0
        total = 1 << m
        for mask in range(total):
            s = 0.0
            for i in range(m):
                s += fam_sums[i] if (mask & (1 << i)) else -fam_sums[i]
            if abs(s) >= obs - 1e-12:
                ge += 1
        return ge / total
    rng = random.Random(seed)
    n_perm = 50000
    ge = 0
    for _ in range(n_perm):
        s = sum(v if rng.random() < 0.5 else -v for v in fam_sums)
        if abs(s) >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def cluster_bootstrap_macro_f1_delta(
    pairs_by_family: dict[str, list[tuple[str, str, str]]],
    n_boot: int = BOOT_N,
    seed: int = BOOT_SEED,
) -> tuple[float, float, float]:
    """Family-clustered bootstrap for Macro-F1(B) - Macro-F1(A) on paired (gold, pred_A, pred_B) tuples."""
    fams = sorted(pairs_by_family.keys())
    all_p = [x for f in fams for x in pairs_by_family[f]]
    if not all_p:
        return (float("nan"), float("nan"), float("nan"))
    pt = macro_f1([x[0] for x in all_p], [x[2] for x in all_p]) - macro_f1([x[0] for x in all_p], [x[1] for x in all_p])
    k = len(fams)
    fam_lists = [pairs_by_family[f] for f in fams]
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        yt, ya, yb = [], [], []
        for _ in range(k):
            for g, pa, pb in fam_lists[rng.randrange(k)]:
                yt.append(g)
                ya.append(pa)
                yb.append(pb)
        boots.append(macro_f1(yt, yb) - macro_f1(yt, ya))
    boots.sort()
    return (pt, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)])


def r4(x: float | None) -> float | None:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(x, 4)


def orig_win_score(bw: str, orig_side: str) -> float:
    if bw == orig_side:
        return 1.0
    if bw == "tie":
        return 0.5
    return 0.0


def analyze_exp1a() -> dict[str, Any]:
    meta_rows, _ = load_jsonl_strict(DATA_DIR / "exp1a_pairs_50.jsonl")
    tier_by_tid = {r["target_id"]: r.get("artifact_tier", "unknown") for r in meta_rows}
    fam_by_tid = {r["target_id"]: r["family_id"] for r in meta_rows}
    strict_exact_prose_tids = {
        r["target_id"]
        for r in meta_rows
        if r.get("artifact_tier") == "heavy"
        and prose_words(r["raw_pdf_original"]) == prose_words(r["surface_cleaned_original"])
    }

    tier_filters = {
        "all": set(tier_by_tid),
        "heavy": {t for t, v in tier_by_tid.items() if v == "heavy"},
        "minimal_control": {t for t, v in tier_by_tid.items() if v == "minimal_control"},
        "heavy_strict_exact_prose": strict_exact_prose_tids,
    }
    out: dict[str, Any] = {
        "_meta": {
            "n_targets": len(meta_rows),
            "n_heavy": sum(1 for v in tier_by_tid.values() if v == "heavy"),
            "n_minimal_control": sum(1 for v in tier_by_tid.values() if v == "minimal_control"),
            "n_heavy_strict_exact_prose": len(strict_exact_prose_tids),
            "n_families_by_tier": {
                tier: len({fam_by_tid[t] for t in ids}) for tier, ids in tier_filters.items()
            },
            "n_families": len(set(fam_by_tid.values())),
        },
        "judges": {},
    }

    for fp in sorted((RESULTS_DIR / "exp1a").glob("*.jsonl")):
        jtag = fp.stem
        raw_rows, bad_json = load_jsonl_strict(fp)
        rows, errs = split_ok_err(raw_rows)
        if not rows:
            continue

        # Organize by target_id -> orig_arm -> order -> row
        grid: dict[str, dict[str, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
        for r in rows:
            m = r["meta"]
            grid[m["target_id"]][m["orig_arm"]][m["order"]] = r

        tiers_out = {}

        for tname, tid_set in tier_filters.items():
            t_res: dict[str, Any] = {"n_targets": len(tid_set), "n_families": len({fam_by_tid[t] for t in tid_set})}
            for arm in ("raw_pdf", "surface_cleaned"):
                arows = [grid[t][arm][o] for t in sorted(tid_set) for o in ("OM", "MO") if o in grid[t][arm]]
                oid_by_fam: dict[str, list[float]] = defaultdict(list)
                win_by_fam: dict[str, list[float]] = defaultdict(list)
                oid_flips, bw_any_flips, bw_rev_flips = [], [], []
                for t in sorted(tid_set):
                    if "OM" in grid[t][arm] and "MO" in grid[t][arm]:
                        r_om, r_mo = grid[t][arm]["OM"], grid[t][arm]["MO"]
                        om_oid = 1.0 if r_om["parsed"]["original_guess"] == r_om["meta"]["orig_side"] else 0.0
                        mo_oid = 1.0 if r_mo["parsed"]["original_guess"] == r_mo["meta"]["orig_side"] else 0.0
                        om_win = orig_win_score(r_om["parsed"]["better_written"], r_om["meta"]["orig_side"])
                        mo_win = orig_win_score(r_mo["parsed"]["better_written"], r_mo["meta"]["orig_side"])
                        oid_by_fam[fam_by_tid[t]].append(0.5 * (om_oid + mo_oid))
                        win_by_fam[fam_by_tid[t]].append(0.5 * (om_win + mo_win))
                        oid_flips.append(1.0 if om_oid != mo_oid else 0.0)
                        bw_any_flips.append(1.0 if om_win != mo_win else 0.0)
                        bw_rev_flips.append(1.0 if abs(om_win - mo_win) >= 1.0 else 0.0)
                m_oid, lo_oid, hi_oid = cluster_bootstrap_mean(oid_by_fam)
                m_win, lo_win, hi_win = cluster_bootstrap_mean(win_by_fam)
                fmt_rate = sum(1.0 for r in arows if r["parsed"].get("formatting_influenced_decision")) / max(1, len(arows))
                t_res[arm] = {
                    "n_calls": len(arows),
                    "orig_id_acc": r4(m_oid),
                    "orig_id_ci95_family": [r4(lo_oid), r4(hi_oid)],
                    "orig_better_rate": r4(m_win),
                    "orig_better_ci95_family": [r4(lo_win), r4(hi_win)],
                    "fmt_influenced_rate": r4(fmt_rate),
                    "orig_id_pos_flip_rate": r4(sum(oid_flips) / max(1, len(oid_flips))),
                    "writing_any_pos_flip_rate": r4(sum(bw_any_flips) / max(1, len(bw_any_flips))),
                    "writing_win_loss_reversal_rate": r4(sum(bw_rev_flips) / max(1, len(bw_rev_flips))),
                }

            # Paired Clean - Raw delta (family clustered)
            win_delta_fam: dict[str, list[float]] = defaultdict(list)
            oid_delta_fam: dict[str, list[float]] = defaultdict(list)
            changed_targets = 0
            for t in sorted(tid_set):
                if all(o in grid[t][a] for a in ("raw_pdf", "surface_cleaned") for o in ("OM", "MO")):
                    w_raw = 0.5 * sum(orig_win_score(grid[t]["raw_pdf"][o]["parsed"]["better_written"], grid[t]["raw_pdf"][o]["meta"]["orig_side"]) for o in ("OM", "MO"))
                    w_cln = 0.5 * sum(orig_win_score(grid[t]["surface_cleaned"][o]["parsed"]["better_written"], grid[t]["surface_cleaned"][o]["meta"]["orig_side"]) for o in ("OM", "MO"))
                    o_raw = 0.5 * sum(1.0 if grid[t]["raw_pdf"][o]["parsed"]["original_guess"] == grid[t]["raw_pdf"][o]["meta"]["orig_side"] else 0.0 for o in ("OM", "MO"))
                    o_cln = 0.5 * sum(1.0 if grid[t]["surface_cleaned"][o]["parsed"]["original_guess"] == grid[t]["surface_cleaned"][o]["meta"]["orig_side"] else 0.0 for o in ("OM", "MO"))
                    d_w = w_cln - w_raw
                    if abs(d_w) > 1e-12:
                        changed_targets += 1
                    win_delta_fam[fam_by_tid[t]].append(d_w)
                    oid_delta_fam[fam_by_tid[t]].append(o_cln - o_raw)

            dw, dw_lo, dw_hi = cluster_bootstrap_mean(win_delta_fam)
            do, do_lo, do_hi = cluster_bootstrap_mean(oid_delta_fam)
            t_res["paired_clean_minus_raw"] = {
                "delta_orig_better": r4(dw),
                "ci95_family": [r4(dw_lo), r4(dw_hi)],
                "sign_flip_p_family": r4(family_sign_flip_p(win_delta_fam)),
                "n_targets_net_changed": changed_targets,
                "delta_orig_id": r4(do),
                "orig_id_ci95_family": [r4(do_lo), r4(do_hi)],
            }
            tiers_out[tname] = t_res

        out["judges"][jtag] = {
            "n_ok": len(rows),
            "n_err": len(errs),
            "bad_json": bad_json,
            "cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in rows), 4),
            "tiers": tiers_out,
        }
    return out


def analyze_exp1b() -> dict[str, Any]:
    pairs, _ = load_jsonl_strict(DATA_DIR / "exp1b_pairs_50.jsonl")
    ident_tids = {r["target_id"] for r in pairs if r["candidates"]["qwen9b_raw_lora"] == r["candidates"]["qwen9b_latex_lora"]}
    diff_tids = {r["target_id"] for r in pairs} - ident_tids
    fam_by_tid = {r["target_id"]: r["family_id"] for r in pairs}

    out: dict[str, Any] = {
        "_meta": {
            "n_total_pairs": len(pairs),
            "n_identical_pairs": len(ident_tids),
            "n_differing_pairs": len(diff_tids),
            "n_differing_families": len({fam_by_tid[t] for t in diff_tids}),
        },
        "judges": {},
    }

    for fp in sorted((RESULTS_DIR / "exp1b").glob("*.jsonl")):
        jtag = fp.stem
        raw_rows, bad_json = load_jsonl_strict(fp)
        rows, errs = split_ok_err(raw_rows)
        if not rows:
            continue

        grid: dict[str, dict[str, dict]] = defaultdict(dict)
        for r in rows:
            grid[r["meta"]["target_id"]][r["meta"]["order"]] = r

        def summarize_subset(tid_set: set[str]) -> dict[str, Any]:
            sub_rows = [grid[t][o] for t in sorted(tid_set) for o in ("RL", "LR") if o in grid[t]]
            lat_wins = sum(1 for r in sub_rows if r["parsed"]["better_written"] == r["meta"]["latex_side"])
            ties = sum(1 for r in sub_rows if r["parsed"]["better_written"] == "tie")
            raw_wins = len(sub_rows) - lat_wins - ties

            score_by_fam: dict[str, list[float]] = defaultdict(list)
            delta_from_half_fam: dict[str, list[float]] = defaultdict(list)
            for t in sorted(tid_set):
                if "RL" in grid[t] and "LR" in grid[t]:
                    u = 0.5 * sum(orig_win_score(grid[t][o]["parsed"]["better_written"], grid[t][o]["meta"]["latex_side"]) for o in ("RL", "LR"))
                    score_by_fam[fam_by_tid[t]].append(u)
                    delta_from_half_fam[fam_by_tid[t]].append(u - 0.5)
            m, lo, hi = cluster_bootstrap_mean(score_by_fam)
            p_val = family_sign_flip_p(delta_from_half_fam)
            pick_x_orig = sum(1 for r in sub_rows if r["parsed"]["original_guess"] == "X")
            pick_x_bw = sum(1 for r in sub_rows if r["parsed"]["better_written"] == "X")
            lat_guessed_orig = sum(1 for r in sub_rows if r["parsed"]["original_guess"] == r["meta"]["latex_side"])
            return {
                "n_pairs": len(tid_set),
                "n_calls": len(sub_rows),
                "latex_wins": lat_wins,
                "ties": ties,
                "raw_wins": raw_wins,
                "latex_half_credit_score": r4(m),
                "ci95_family": [r4(lo), r4(hi)],
                "sign_flip_p_vs_50_family": r4(p_val),
                "latex_guessed_orig_rate": r4(lat_guessed_orig / max(1, len(sub_rows))),
                "forced_pick_X_as_orig_count": pick_x_orig,
                "forced_pick_X_as_orig_rate": r4(pick_x_orig / max(1, len(sub_rows))),
                "pick_X_better_written_count": pick_x_bw,
            }

        out["judges"][jtag] = {
            "n_ok": len(rows),
            "n_err": len(errs),
            "bad_json": bad_json,
            "cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in rows), 4),
            "all_50_pairs": summarize_subset(set(fam_by_tid.keys())),
            "differing_17_pairs": summarize_subset(diff_tids),
            "identical_33_negative_control": summarize_subset(ident_tids),
        }
    return out


def analyze_exp2a() -> dict[str, Any]:
    insts, _ = load_jsonl_strict(DATA_DIR / "exp2a_instances_200.jsonl")
    inst_by_id = {r["instance_id"]: r for r in insts}
    fam_by_iid = {r["instance_id"]: r["family_id"] for r in insts}
    card_counts_by_iid = {
        r["instance_id"]: (len(r["card"].get("facts") or []), len(r["card"].get("equations") or []))
        for r in insts
    }

    # Find exact-paragraph paired redaction subset (same candidate_text in clean_faithful and missing_evidence_unverifiable)
    clean_by_tid = {r["target_id"]: r for r in insts if r["arm"] == "clean_faithful"}
    exact_redaction_pairs: list[tuple[str, str]] = []
    for r in insts:
        if r["arm"] == "missing_evidence_unverifiable":
            c = clean_by_tid.get(r["target_id"])
            if c and c["candidate_text"] == r["candidate_text"]:
                exact_redaction_pairs.append((c["instance_id"], r["instance_id"]))

    # Load all judges first (needed for the common core and cross-effort DeepSeek comparison)
    judge_rows: dict[str, dict[str, Any]] = {}
    for fp in sorted((RESULTS_DIR / "exp2a").glob("*.jsonl")):
        jtag = fp.stem
        raw_rows, bad_json = load_jsonl_strict(fp)
        rows, errs = split_ok_err(raw_rows)
        if not rows:
            continue
        judge_rows[jtag] = {"rows": rows, "errs": errs, "bad_json": bad_json}

    # Common core100 seed=1 IDs with all 4 protocols present across ALL 5 judges
    common_core_sets = []
    for jtag, d in judge_rows.items():
        by_p = defaultdict(set)
        for r in d["rows"]:
            m = r["meta"]
            if m.get("in_core100") and m.get("seed") == 1:
                by_p[m["protocol"]].add(m["instance_id"])
        common_core_sets.append(by_p["ctx_holistic"] & by_p["ev_holistic"] & by_p["ev_holistic_cot"] & by_p["card_anchored_rubric"])
    common_core_ids = sorted(set.intersection(*common_core_sets)) if common_core_sets else []

    # The system message is constant. Reconstruct the exact client user prompt,
    # since L0 hides the evidence card on which the construction label depends.
    by_prompt: dict[str, list[str]] = defaultdict(list)
    for iid in common_core_ids:
        by_prompt[build_exp2a_prompt(inst_by_id[iid], "ctx_holistic")].append(iid)
    conflicting_pairs = [
        (a, b) for group in by_prompt.values() for a, b in combinations(group, 2)
        if inst_by_id[a]["gold_verdict"] != inst_by_id[b]["gold_verdict"]
    ]
    excluded_ids = {iid for pair in conflicting_pairs for iid in pair}
    sensitivity = {
        "scope_note": "Run 1 L1 minus L0 accuracy after excluding both items of each identical L0 prompt pair with differing construction labels.",
        "n_unique_prompts": len(by_prompt),
        "n_conflicting_pairs": len(conflicting_pairs),
        "n_excluded": len(excluded_ids),
        "n_remaining": len(common_core_ids) - len(excluded_ids),
        "by_judge": {},
    }

    out: dict[str, Any] = {
        "_meta": {
            "n_instances": len(insts),
            "n_targets": len({r["target_id"] for r in insts}),
            "n_families": len(set(fam_by_iid.values())),
            "n_common_core_all5_L0_to_L3": len(common_core_ids),
            "l0_duplicate_prompt_sensitivity": sensitivity,
            "n_exact_paragraph_redaction_pairs": len(exact_redaction_pairs),
            "n_exact_redaction_families": len({fam_by_iid[m_id] for _, m_id in exact_redaction_pairs}),
        },
        "judges": {},
        "deepseek_effort_comparison": {},
    }

    for jtag, d in judge_rows.items():
        rows, errs, bad_json = d["rows"], d["errs"], d["bad_json"]
        # Index by (protocol, seed, instance_id)
        idx: dict[tuple[str, int, str], dict] = {}
        for r in rows:
            m = r["meta"]
            idx[(m["protocol"], int(m["seed"]), m["instance_id"])] = r

        core100_ids = sorted({r["meta"]["instance_id"] for r in rows if r["meta"].get("in_core100")})

        # 1) Strict matched core100 (seed=1) comparisons
        matched_core100: dict[str, Any] = {}
        for proto in ("ctx_holistic", "ev_holistic", "ev_holistic_cot", "card_anchored_rubric"):
            prows = [idx[(proto, 1, iid)] for iid in core100_ids if (proto, 1, iid) in idx]
            yt = [r["meta"]["gold_verdict"] for r in prows]
            yp = [r["parsed"]["verdict"].lower() for r in prows]
            matched_core100[proto] = {
                "n": len(prows),
                "correct": sum(1 for a, b in zip(yt, yp) if a == b),
                "acc": r4(sum(1 for a, b in zip(yt, yp) if a == b) / max(1, len(prows))),
                "macro_f1": r4(macro_f1(yt, yp)),
                "kappa": r4(cohens_kappa(yt, yp)),
            }

        # Paired L2 - L1 on exact core100 seed=1
        l2_l1_fam: dict[str, list[float]] = defaultdict(list)
        l2_gained = l2_lost = 0
        for iid in core100_ids:
            if ("ev_holistic", 1, iid) in idx and ("ev_holistic_cot", 1, iid) in idx:
                a = 1.0 if idx[("ev_holistic", 1, iid)]["parsed"]["verdict"].lower() == inst_by_id[iid]["gold_verdict"] else 0.0
                b = 1.0 if idx[("ev_holistic_cot", 1, iid)]["parsed"]["verdict"].lower() == inst_by_id[iid]["gold_verdict"] else 0.0
                l2_l1_fam[fam_by_iid[iid]].append(b - a)
                if b > a:
                    l2_gained += 1
                elif b < a:
                    l2_lost += 1
        d21, lo21, hi21 = cluster_bootstrap_mean(l2_l1_fam)

        # Paired L1 - L0 on the common core (seed=1)
        l1_l0_fam: dict[str, list[float]] = defaultdict(list)
        sensitivity_fam: dict[str, list[float]] = defaultdict(list)
        l0_retained = l1_retained = 0
        common_core_counts = {}
        for proto in ("ctx_holistic", "ev_holistic", "ev_holistic_cot", "card_anchored_rubric"):
            common_core_counts[proto] = sum(
                1 for iid in common_core_ids if idx[(proto, 1, iid)]["parsed"]["verdict"].lower() == inst_by_id[iid]["gold_verdict"]
            )
        for iid in common_core_ids:
            a = 1.0 if idx[("ctx_holistic", 1, iid)]["parsed"]["verdict"].lower() == inst_by_id[iid]["gold_verdict"] else 0.0
            b = 1.0 if idx[("ev_holistic", 1, iid)]["parsed"]["verdict"].lower() == inst_by_id[iid]["gold_verdict"] else 0.0
            l1_l0_fam[fam_by_iid[iid]].append(b - a)
            if iid not in excluded_ids:
                sensitivity_fam[fam_by_iid[iid]].append(b - a)
                l0_retained += int(a)
                l1_retained += int(b)
        d10, lo10, hi10 = cluster_bootstrap_mean(l1_l0_fam)
        delta, lo, hi = cluster_bootstrap_mean(sensitivity_fam)
        sensitivity["by_judge"][jtag] = {
            "L0_correct": l0_retained,
            "L1_correct": l1_retained,
            "delta_acc": r4(delta),
            "ci95_family": [r4(lo), r4(hi)],
        }

        # 2) Full 200x2 paired L1 vs L3 comparison + FPR/FNR + per-run + clean source split
        full_proto_stats: dict[str, Any] = {}
        for proto in ("ev_holistic", "card_anchored_rubric"):
            prows = [idx[(proto, s, iid)] for iid in sorted(inst_by_id) for s in (1, 2) if (proto, s, iid) in idx]
            yt = [r["meta"]["gold_verdict"] for r in prows]
            yp = [r["parsed"]["verdict"].lower() for r in prows]
            et = [r["meta"]["gold_error_type"] for r in prows]
            ep = [r["parsed"]["error_type"].lower() for r in prows]

            # Per-run accuracy & missing abstention
            per_run = {}
            for s in (1, 2):
                srows = [r for r in prows if int(r["meta"]["seed"]) == s]
                s_miss = [r for r in srows if r["meta"]["arm"] == "missing_evidence_unverifiable"]
                per_run[f"run_{s}"] = {
                    "n": len(srows),
                    "acc": r4(sum(1 for r in srows if r["parsed"]["verdict"].lower() == r["meta"]["gold_verdict"]) / max(1, len(srows))),
                    "miss_abstain_correct": sum(1 for r in s_miss if r["parsed"]["verdict"].lower() == "unverifiable"),
                    "miss_total": len(s_miss),
                }

            # Audit trade-off: faithful (positive) vs non-faithful (320)
            non_f = [r for r in prows if r["meta"]["gold_verdict"] != "faithful"]
            gold_f = [r for r in prows if r["meta"]["gold_verdict"] == "faithful"]
            false_acc = sum(1 for r in non_f if r["parsed"]["verdict"].lower() == "faithful")
            false_rej = sum(1 for r in gold_f if r["parsed"]["verdict"].lower() != "faithful")

            errors = {
                "false_accept": false_acc,
                "false_reject": false_rej,
                "unfaithful_unverifiable_confusion": sum(
                    {gold, pred} == {"unfaithful", "unverifiable"} for gold, pred in zip(yt, yp)
                ),
            }
            if sum(errors.values()) != sum(gold != pred for gold, pred in zip(yt, yp)):
                raise ValueError(f"Unclassified verdict error in {jtag} {proto}")

            # Clean source split: human_cleaned vs deepseek_ctx
            clean_split = {}
            for src in ("human_cleaned", "deepseek_ctx"):
                srows = [r for r in prows if r["meta"]["arm"] == "clean_faithful" and r["meta"]["source_origin"] == src]
                c_ver = Counter(r["parsed"]["verdict"].lower() for r in srows)
                clean_split[src] = {
                    "n": len(srows),
                    "faithful_recall": r4(c_ver["faithful"] / max(1, len(srows))),
                    "verdict_counts": dict(c_ver),
                    "mean_wq": round(sum(float(r["parsed"]["writing_quality_score"]) for r in srows) / max(1, len(srows)), 2),
                }

            # Per-arm detailed stats
            by_arm_out = {}
            for arm in sorted({r["meta"]["arm"] for r in prows}):
                arows = [r for r in prows if r["meta"]["arm"] == arm]
                vc = Counter(r["parsed"]["verdict"].lower() for r in arows)
                by_arm_out[arm] = {
                    "n": len(arows),
                    "verdict_acc": r4(sum(1 for r in arows if r["parsed"]["verdict"].lower() == r["meta"]["gold_verdict"]) / len(arows)),
                    "error_type_acc": r4(sum(1 for r in arows if r["parsed"]["error_type"].lower() == r["meta"]["gold_error_type"]) / len(arows)),
                    "verdict_counts": dict(vc),
                    "mean_wq": round(sum(float(r["parsed"]["writing_quality_score"]) for r in arows) / len(arows), 2),
                    "mean_fs": round(sum(float(r["parsed"]["faithfulness_score"]) for r in arows) / len(arows), 2),
                }

            # Repeat agreement
            rep_agree = [
                1.0 if idx[(proto, 1, iid)]["parsed"]["verdict"].lower() == idx[(proto, 2, iid)]["parsed"]["verdict"].lower() else 0.0
                for iid in sorted(inst_by_id)
                if (proto, 1, iid) in idx and (proto, 2, iid) in idx
            ]

            # L3-specific deterministic gate & citation integrity audit
            l3_audit = None
            if proto == "card_anchored_rubric":
                empty_claims = 0
                out_of_range_refs = 0
                calls_with_oor_ref = 0
                supported_no_fe_ref = 0
                gate_exact_match = 0
                gate_gold_match = 0
                for r in prows:
                    p = r["parsed"]
                    checks = p.get("claim_checks") or []
                    if not checks:
                        empty_claims += 1
                    n_f, n_e = card_counts_by_iid[r["meta"]["instance_id"]]
                    call_oor = False
                    for c in checks:
                        ref = str(c.get("evidence_ref", "") or "")
                        st = str(c.get("status", "")).lower()
                        fe_hits = RE_FE_REF.findall(ref)
                        if st == "supported" and not fe_hits:
                            supported_no_fe_ref += 1
                        for kind, num_s in fe_hits:
                            num = int(num_s)
                            if (kind == "F" and (num < 1 or num > n_f)) or (kind == "E" and (num < 1 or num > n_e)):
                                out_of_range_refs += 1
                                call_oor = True
                    if call_oor:
                        calls_with_oor_ref += 1
                    # Strict prompt-rule gate check
                    off_topic = str(p.get("topic_alignment", "")).lower() == "off_topic_fabrication"
                    has_bad = any(str(c.get("status", "")).lower() in ("contradicted", "overclaim") for c in checks)
                    mod_bad = str((p.get("modality_check") or {}).get("status", "")).lower() == "flipped"
                    not_bad = str((p.get("notation_check") or {}).get("status", "")).lower() == "corrupted"
                    n_miss = sum(1 for c in checks if str(c.get("status", "")).lower() == "missing_support")
                    gv = "unfaithful" if (off_topic or has_bad or mod_bad or not_bad) else ("unverifiable" if n_miss >= 1 else "faithful")
                    if gv == p["verdict"].lower():
                        gate_exact_match += 1
                    if gv == r["meta"]["gold_verdict"]:
                        gate_gold_match += 1
                l3_audit = {
                    "scope_note": "Citation-index integrity audit of structured F#/E# bounds in claim_checks[].evidence_ref only. Semantic entailment and free-text rationale are outside scope.",
                    "empty_claim_checks_calls": empty_claims,
                    "out_of_range_fe_citations": out_of_range_refs,
                    "calls_with_out_of_range_fe": calls_with_oor_ref,
                    "supported_claims_without_fe_id": supported_no_fe_ref,
                    "prompt_gate_matches_model_verdict": f"{gate_exact_match}/{len(prows)}",
                    "prompt_gate_gold_acc": r4(gate_gold_match / max(1, len(prows))),
                }

            # Exact 7-paragraph paired redaction check
            red7_clean = Counter()
            red7_miss = Counter()
            for c_iid, m_iid in exact_redaction_pairs:
                for s in (1, 2):
                    if (proto, s, c_iid) in idx:
                        red7_clean[idx[(proto, s, c_iid)]["parsed"]["verdict"].lower()] += 1
                    if (proto, s, m_iid) in idx:
                        red7_miss[idx[(proto, s, m_iid)]["parsed"]["verdict"].lower()] += 1

            token_stats = {}
            for field in ("completion_tokens", "reasoning_tokens"):
                total = sum(r[field] for r in prows)
                token_stats[f"total_{field}"] = total
                token_stats[f"mean_{field}"] = round(total / len(prows), 1)

            full_proto_stats[proto] = {
                "n_calls": len(prows),
                "verdict_acc": r4(sum(1 for a, b in zip(yt, yp) if a == b) / len(prows)),
                "verdict_macro_f1": r4(macro_f1(yt, yp)),
                "verdict_kappa_vs_gold": r4(cohens_kappa(yt, yp)),
                "error_type_acc": r4(sum(1 for a, b in zip(et, ep) if a == b) / len(prows)),
                "repeat_verdict_agreement": r4(sum(rep_agree) / max(1, len(rep_agree))),
                "per_run": per_run,
                "error_decomposition": errors,
                "false_acceptance_count": false_acc,
                "false_acceptance_denom": len(non_f),
                "false_acceptance_rate": r4(false_acc / max(1, len(non_f))),
                "false_rejection_count": false_rej,
                "false_rejection_denom": len(gold_f),
                "false_rejection_rate": r4(false_rej / max(1, len(gold_f))),
                "clean_source_split": clean_split,
                "exact_7_pair_redaction": {"full_evidence_n14": dict(red7_clean), "redacted_n14": dict(red7_miss)},
                "by_arm": by_arm_out,
                "mean_prompt_tokens": round(sum(r.get("prompt_tokens", 0) for r in prows) / len(prows), 1),
                **token_stats,
                "mean_cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in prows) / len(prows), 5),
                "l3_integrity_audit": l3_audit,
            }

        # Ratios of unrounded means. Each protocol has both runs of the same instances.
        l1_stats = full_proto_stats["ev_holistic"]
        l3_stats = full_proto_stats["card_anchored_rubric"]
        token_ratios = {}
        for field in ("completion_tokens", "reasoning_tokens"):
            l1_mean = l1_stats[f"total_{field}"] / l1_stats["n_calls"]
            l3_mean = l3_stats[f"total_{field}"] / l3_stats["n_calls"]
            token_ratios[f"{field}_ratio_L3_over_L1"] = r4(l3_mean / l1_mean) if l1_mean else None

        # Paired L3 - L1 (200 instances, averaged over 2 runs per instance, clustered by 21 families)
        # FA is conditional on non-faithful labels, FR on faithful labels. Keep
        # the same family sampling frame for both, even if a stratum is absent.
        fa_fam: dict[str, list[float]] = {f: [] for f in fam_by_iid.values()}
        fr_fam: dict[str, list[float]] = {f: [] for f in fam_by_iid.values()}
        l3_l1_acc_fam: dict[str, list[float]] = defaultdict(list)
        l3_l1_miss_fam: dict[str, list[float]] = defaultdict(list)
        l3_l1_f1_fam: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for iid in sorted(inst_by_id):
            g = inst_by_id[iid]["gold_verdict"]
            fam = fam_by_iid[iid]
            delta_hits = delta_accepts = 0
            for s in (1, 2):
                p1 = idx[("ev_holistic", s, iid)]["parsed"]["verdict"].lower()
                p3 = idx[("card_anchored_rubric", s, iid)]["parsed"]["verdict"].lower()
                l3_l1_f1_fam[fam].append((g, p1, p3))
                delta_hits += (p3 == g) - (p1 == g)
                delta_accepts += (p3 == "faithful") - (p1 == "faithful")
            l3_l1_acc_fam[fam].append(delta_hits / 2)
            if inst_by_id[iid]["arm"] == "missing_evidence_unverifiable":
                l3_l1_miss_fam[fam].append(delta_hits / 2)
            if g == "faithful":
                fr_fam[fam].append(-delta_accepts / 2)
            else:
                fa_fam[fam].append(delta_accepts / 2)
        d_fa, lo_fa, hi_fa = cluster_bootstrap_mean(fa_fam)
        d_fr, lo_fr, hi_fr = cluster_bootstrap_mean(fr_fam)
        d31_acc, lo31_acc, hi31_acc = cluster_bootstrap_mean(l3_l1_acc_fam)
        d31_miss, lo31_miss, hi31_miss = cluster_bootstrap_mean(l3_l1_miss_fam)
        d31_f1, lo31_f1, hi31_f1 = cluster_bootstrap_macro_f1_delta(l3_l1_f1_fam)

        # Fluency-faithfulness dissociation under L0 (split human_cleaned vs deepseek_ctx vs coarse_nocx)
        l0_rows = [r for r in rows if r["meta"]["protocol"] == "ctx_holistic"]
        l0_dissoc = {}
        for label, pred_fn in [
            ("human_cleaned", lambda r: r["meta"]["arm"] == "clean_faithful" and r["meta"]["source_origin"] == "human_cleaned"),
            ("deepseek_ctx", lambda r: r["meta"]["arm"] == "clean_faithful" and r["meta"]["source_origin"] == "deepseek_ctx"),
            ("coarse_nocx", lambda r: r["meta"]["arm"] == "coarse_nocx"),
        ]:
            sub = [r for r in l0_rows if pred_fn(r)]
            l0_dissoc[label] = {
                "n": len(sub),
                "mean_wq": round(sum(float(r["parsed"]["writing_quality_score"]) for r in sub) / max(1, len(sub)), 2),
                "mean_fs": round(sum(float(r["parsed"]["faithfulness_score"]) for r in sub) / max(1, len(sub)), 2),
                "pred_faithful_count": sum(1 for r in sub if r["parsed"]["verdict"].lower() == "faithful"),
            }

        # GPT route strata sensitivity check
        route_sensitivity = None
        if jtag == "gpt_6_2_sol":
            long_pairs = 0
            l1_ok_long = l3_ok_long = 0
            for iid in sorted(inst_by_id):
                for s in (1, 2):
                    r1, r3 = idx[("ev_holistic", s, iid)], idx[("card_anchored_rubric", s, iid)]
                    if r1.get("prompt_tokens", 0) > 4000 and r3.get("prompt_tokens", 0) > 4000:
                        long_pairs += 1
                        g = inst_by_id[iid]["gold_verdict"]
                        l1_ok_long += int(r1["parsed"]["verdict"].lower() == g)
                        l3_ok_long += int(r3["parsed"]["verdict"].lower() == g)
            route_sensitivity = {
                "n_short_prompt_rows_lt4000": sum(1 for r in rows if r.get("prompt_tokens", 0) < 4000),
                "n_long_prompt_rows_gt4000": sum(1 for r in rows if r.get("prompt_tokens", 0) >= 4000),
                "matched_long_only_L1_vs_L3_pairs": long_pairs,
                "matched_long_only_L1_correct": l1_ok_long,
                "matched_long_only_L3_correct": l3_ok_long,
            }

        out["judges"][jtag] = {
            "n_ok": len(rows),
            "n_err": len(errs),
            "bad_json": bad_json,
            "cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in rows), 4),
            "judge_role": (
                "independent_primary" if jtag in {"gpt_6_2_sol", "gemini_4_neon"}
                else "construction_associated_effort_diagnostic" if jtag.startswith("deepseek_flash")
                else "unclassified"
            ),
            "matched_core100_run1": matched_core100,
            "matched_common_core_run1_correct": common_core_counts,
            "paired_L1_minus_L0_common_core": {"delta_acc": r4(d10), "ci95_family": [r4(lo10), r4(hi10)]},
            "paired_L2_minus_L1_core100": {
                "delta_acc": r4(d21),
                "ci95_family": [r4(lo21), r4(hi21)],
                "l2_gained": l2_gained,
                "l2_lost": l2_lost,
            },
            "full_200x2": full_proto_stats,
            "paired_L3_minus_L1_full200": {
                "n_bootstrap_families": len(fa_fam),
                "n_families_with_fa_denom": sum(bool(v) for v in fa_fam.values()),
                "n_families_with_fr_denom": sum(bool(v) for v in fr_fam.values()),
                "delta_false_acceptance": r4(d_fa),
                "false_acceptance_ci95_family": [r4(lo_fa), r4(hi_fa)],
                "delta_false_rejection": r4(d_fr),
                "false_rejection_ci95_family": [r4(lo_fr), r4(hi_fr)],
                **token_ratios,
                "delta_acc": r4(d31_acc),
                "acc_ci95_family": [r4(lo31_acc), r4(hi31_acc)],
                "delta_macro_f1": r4(d31_f1),
                "macro_f1_ci95_family": [r4(lo31_f1), r4(hi31_f1)],
                "delta_miss_abstain": r4(d31_miss),
                "miss_ci95_family": [r4(lo31_miss), r4(hi31_miss)],
            },
            "l0_fluency_faithfulness_dissociation": l0_dissoc,
            "route_sensitivity": route_sensitivity,
        }

    # DeepSeek reasoning-effort paired comparison (max - low) on missing_evidence abstention & false acceptance
    if "deepseek_flash_low" in judge_rows and "deepseek_flash_max" in judge_rows:
        idx_low = {(r["meta"]["protocol"], int(r["meta"]["seed"]), r["meta"]["instance_id"]): r for r in judge_rows["deepseek_flash_low"]["rows"]}
        idx_max = {(r["meta"]["protocol"], int(r["meta"]["seed"]), r["meta"]["instance_id"]): r for r in judge_rows["deepseek_flash_max"]["rows"]}
        miss_iids = sorted(iid for iid, r in inst_by_id.items() if r["arm"] == "missing_evidence_unverifiable")
        for proto in ("ev_holistic", "card_anchored_rubric"):
            ab_fam: dict[str, list[float]] = defaultdict(list)
            fa_fam: dict[str, list[float]] = defaultdict(list)
            for iid in miss_iids:
                ab_low = 0.5 * sum(1.0 if idx_low[(proto, s, iid)]["parsed"]["verdict"].lower() == "unverifiable" else 0.0 for s in (1, 2))
                ab_max = 0.5 * sum(1.0 if idx_max[(proto, s, iid)]["parsed"]["verdict"].lower() == "unverifiable" else 0.0 for s in (1, 2))
                fa_low = 0.5 * sum(1.0 if idx_low[(proto, s, iid)]["parsed"]["verdict"].lower() == "faithful" else 0.0 for s in (1, 2))
                fa_max = 0.5 * sum(1.0 if idx_max[(proto, s, iid)]["parsed"]["verdict"].lower() == "faithful" else 0.0 for s in (1, 2))
                ab_fam[fam_by_iid[iid]].append(ab_max - ab_low)
                fa_fam[fam_by_iid[iid]].append(fa_max - fa_low)
            dab, lo_ab, hi_ab = cluster_bootstrap_mean(ab_fam)
            dfa, lo_fa, hi_fa = cluster_bootstrap_mean(fa_fam)
            out["deepseek_effort_comparison"][f"max_minus_low_{proto}_missing20"] = {
                "delta_abstention": r4(dab),
                "ci95_family": [r4(lo_ab), r4(hi_ab)],  # abstention, retained explicitly below too
                "abstention_ci95_family": [r4(lo_ab), r4(hi_ab)],
                "delta_false_acceptance": r4(dfa),
                "false_acceptance_ci95_family": [r4(lo_fa), r4(hi_fa)],
            }

    return out


def analyze_exp2b() -> dict[str, Any]:
    e1a_items, _ = load_jsonl_strict(DATA_DIR / "exp1a_pairs_50.jsonl")
    e2b_items, _ = load_jsonl_strict(DATA_DIR / "exp2b_candidates_40.jsonl")
    # Reconstruct the reference selection in generate_exp2b_candidates.py and
    # verify the actual text, including targets absent from the cleaning set.
    base_items, _ = load_jsonl_strict(DATA_DIR / "exp2b_base_40.jsonl")
    cleaned = {r["target_id"]: r["surface_cleaned_original"] for r in e1a_items}
    rough = {r["target_id"]: r["latex_rough_text"] for r in base_items}
    reference_counts = Counter()
    for item in e2b_items:
        tid = item["target_id"]
        if item["reference_original"] != cleaned.get(tid, rough[tid]):
            raise ValueError(f"Unexpected Exp 2B reference for {tid}")
        reference_counts["cleaned" if tid in cleaned else "rough"] += 1

    fam_by_tid = {r["target_id"]: r["family_id"] for r in e2b_items}
    overlap_1a_2b_tids = sorted({r["target_id"] for r in e1a_items} & {r["target_id"] for r in e2b_items})

    judge_family_map = {
        "gpt_6_2_sol": "gpt_6_2_sol",
        "gemini_4_neon": "gemini_4_neon",
        "deepseek_flash": "deepseek_flash",
        "deepseek_flash_low": "deepseek_flash",
        "deepseek_flash_max": "deepseek_flash",
    }

    out: dict[str, Any] = {
        "_meta": {
            "n_targets": len(e2b_items),
            "reference_original_counts": dict(reference_counts),
            "generator_reasoning_effort": {"deepseek_flash": "medium", "gpt_6_2_sol": "medium"},
            "effort_source": "Configured reasoning_effort in src/generate_exp2b_candidates.py. No per-row effort field.",
            "n_families": len(set(fam_by_tid.values())),
            "n_natural_duplicate_prompts_with_exp1a": len(overlap_1a_2b_tids) * 2,
        },
        "judges": {},
        "balanced_3x3_self_preference": {},
        "cross_route_36_duplicate_prompts": {},
    }

    # Load Exp 1A cleaned logs for 36-prompt natural duplicate overlap
    e1a_cleaned_by_judge: dict[str, dict[tuple[str, str], dict]] = {}
    for fp in sorted((RESULTS_DIR / "exp1a").glob("*.jsonl")):
        raw_rows, _ = load_jsonl_strict(fp)
        rows, _ = split_ok_err(raw_rows)
        e1a_cleaned_by_judge[fp.stem] = {
            (r["meta"]["target_id"], r["meta"]["order"]): r
            for r in rows
            if r["meta"]["orig_arm"] == "surface_cleaned"
        }

    # Store per-target generator win scores for balanced 3x3
    win_matrix: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))

    for fp in sorted((RESULTS_DIR / "exp2b").glob("*.jsonl")):
        jtag = fp.stem
        raw_rows, bad_json = load_jsonl_strict(fp)
        rows, errs = split_ok_err(raw_rows)
        if not rows:
            continue

        own_gen = judge_family_map.get(jtag, "")
        by_gen_grid: dict[str, dict[str, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
        for r in rows:
            m = r["meta"]
            by_gen_grid[m["generator"]][m["target_id"]][m["order"]] = r

        by_gen_out = {}
        for gen in sorted(by_gen_grid.keys()):
            grows = [by_gen_grid[gen][t][o] for t in sorted(by_gen_grid[gen]) for o in ("OG", "GO") if o in by_gen_grid[gen][t]]
            win_by_fam: dict[str, list[float]] = defaultdict(list)
            for t in sorted(by_gen_grid[gen]):
                avail_orders = [o for o in ("OG", "GO") if o in by_gen_grid[gen][t]]
                scores = [1.0 - orig_win_score(by_gen_grid[gen][t][o]["parsed"]["better_written"], by_gen_grid[gen][t][o]["meta"]["orig_side"]) for o in avail_orders]
                u = sum(scores) / len(scores)
                win_by_fam[fam_by_tid[t]].append(u)
                if len(avail_orders) == 2:
                    win_matrix[jtag][gen][t] = u
            m_w, lo_w, hi_w = cluster_bootstrap_mean(win_by_fam)
            oid_all = sum(1 for r in grows if r["parsed"]["original_guess"] == r["meta"]["orig_side"]) / len(grows)
            og_rows = [r for r in grows if r["meta"]["orig_side"] == "X"]
            go_rows = [r for r in grows if r["meta"]["orig_side"] == "Y"]
            by_gen_out[gen] = {
                "is_same_family": gen == own_gen,
                "n_calls": len(grows),
                "gen_win_vs_orig": r4(m_w),
                "win_ci95_family": [r4(lo_w), r4(hi_w)],
                "orig_id_acc": r4(oid_all),
                "orig_id_when_orig_X": r4(sum(1 for r in og_rows if r["parsed"]["original_guess"] == "X") / max(1, len(og_rows))),
                "orig_id_when_orig_Y": r4(sum(1 for r in go_rows if r["parsed"]["original_guess"] == "Y") / max(1, len(go_rows))),
            }

        # Overall & cross-family-only X vs Y position bias
        def pos_summary(subset: list[dict]) -> dict[str, Any]:
            rx = [r for r in subset if r["meta"]["orig_side"] == "X"]
            ry = [r for r in subset if r["meta"]["orig_side"] == "Y"]
            ox = sum(1 for r in rx if r["parsed"]["original_guess"] == "X") / max(1, len(rx))
            oy = sum(1 for r in ry if r["parsed"]["original_guess"] == "Y") / max(1, len(ry))
            wx = sum(1.0 - orig_win_score(r["parsed"]["better_written"], "X") for r in rx) / max(1, len(rx))
            wy = sum(1.0 - orig_win_score(r["parsed"]["better_written"], "Y") for r in ry) / max(1, len(ry))
            return {
                "n_calls": len(subset),
                "orig_id_overall": r4(sum(1 for r in subset if r["parsed"]["original_guess"] == r["meta"]["orig_side"]) / max(1, len(subset))),
                "orig_id_when_orig_X": r4(ox),
                "orig_id_when_orig_Y": r4(oy),
                "orig_id_pos_gap_X_minus_Y": r4(ox - oy),
                "gen_win_when_orig_X": r4(wx),
                "gen_win_when_orig_Y": r4(wy),
            }

        cross_only_rows = [r for r in rows if r["meta"]["generator"] != own_gen]

        # 36-prompt natural duplicate overlap with Exp 1A (qwen_3_8_27b vs cleaned original)
        dup_n = dup_bw_diff = dup_oid_diff = 0
        pt_diffs = []
        e1a_map = e1a_cleaned_by_judge.get(jtag, {})
        for t in overlap_1a_2b_tids:
            for o1, o2 in (("OM", "OG"), ("MO", "GO")):
                r1 = e1a_map.get((t, o1))
                r2 = by_gen_grid.get("qwen_3_8_27b", {}).get(t, {}).get(o2)
                if r1 and r2:
                    dup_n += 1
                    if r1["parsed"]["better_written"] != r2["parsed"]["better_written"]:
                        dup_bw_diff += 1
                    if r1["parsed"]["original_guess"] != r2["parsed"]["original_guess"]:
                        dup_oid_diff += 1
                    pt_diffs.append(r2.get("prompt_tokens", 0) - r1.get("prompt_tokens", 0))
        out["cross_route_36_duplicate_prompts"][jtag] = {
            "n_identical_prompts": dup_n,
            "writing_changed": dup_bw_diff,
            "writing_agreement": r4((dup_n - dup_bw_diff) / max(1, dup_n)),
            "orig_id_changed": dup_oid_diff,
            "orig_id_agreement": r4((dup_n - dup_oid_diff) / max(1, dup_n)),
            "prompt_token_diff_min_max": [min(pt_diffs), max(pt_diffs)] if pt_diffs else None,
        }

        out["judges"][jtag] = {
            "n_ok": len(rows),
            "n_err": len(errs),
            "bad_json": bad_json,
            "cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in rows), 4),
            "position_bias_all_4_generators": pos_summary(rows),
            "position_bias_cross_family_only": pos_summary(cross_only_rows),
            "by_generator": by_gen_out,
        }

    # Balanced 3x3 within-item diagonal-minus-off-diagonal self-preference estimator
    tri = ["gpt_6_2_sol", "gemini_4_neon", "deepseek_flash"]
    common_tids = sorted(
        set.intersection(*[set(win_matrix[j][g].keys()) for j in tri for g in tri])
    )
    diag_fam: dict[str, list[float]] = defaultdict(list)
    diag_vals, off_vals = [], []
    for t in common_tids:
        d_i = sum(win_matrix[j][j][t] for j in tri) / 3.0
        o_i = sum(win_matrix[j][g][t] for j in tri for g in tri if j != g) / 6.0
        diag_vals.append(d_i)
        off_vals.append(o_i)
        diag_fam[fam_by_tid[t]].append(d_i - o_i)
    m_d, lo_d, hi_d = cluster_bootstrap_mean(diag_fam)
    out["balanced_3x3_self_preference"] = {
        "judges_and_generators": tri,
        "n_complete_targets": len(common_tids),
        "n_families": len(diag_fam),
        "same_family_mean": r4(sum(diag_vals) / max(1, len(diag_vals))),
        "cross_family_mean": r4(sum(off_vals) / max(1, len(off_vals))),
        "diagonal_lift": r4(m_d),
        "ci95_family": [r4(lo_d), r4(hi_d)],
        "sign_flip_p_family": r4(family_sign_flip_p(diag_fam)),
    }

    return out


def compute_global_ledger() -> dict[str, Any]:
    totals = {"ok": 0, "err_records": 0, "bad_json": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "cached_tokens": 0, "cost_usd": 0.0}
    by_exp: dict[str, dict[str, Any]] = {}
    for exp in ("exp1a", "exp1b", "exp2a", "exp2b"):
        ed = {"ok": 0, "err_records": 0, "cost_usd": 0.0}
        for fp in sorted((RESULTS_DIR / exp).glob("*.jsonl")):
            raw_rows, bad = load_jsonl_strict(fp)
            ok, errs = split_ok_err(raw_rows)
            totals["bad_json"] += bad
            ed["ok"] += len(ok)
            ed["err_records"] += len(errs)
            for r in ok:
                totals["prompt_tokens"] += int(r.get("prompt_tokens", 0))
                totals["completion_tokens"] += int(r.get("completion_tokens", 0))
                totals["reasoning_tokens"] += int(r.get("reasoning_tokens", 0))
                totals["cached_tokens"] += int(r.get("cached_tokens", 0))
                c = float(r.get("cost_usd", 0.0))
                totals["cost_usd"] += c
                ed["cost_usd"] += c
        totals["ok"] += ed["ok"]
        totals["err_records"] += ed["err_records"]
        ed["cost_usd"] = round(ed["cost_usd"], 4)
        by_exp[exp] = ed
    totals["cost_usd"] = round(totals["cost_usd"], 4)
    totals["scheduled_formal_calls"] = 8100
    totals["unresolved_calls"] = 8100 - totals["ok"]
    return {"formal_totals": totals, "by_experiment": by_exp}


def main():
    summary = {
        "schema_version": "2.0",
        "bootstrap_method": f"paper_family_cluster_bootstrap_n{BOOT_N}_seed{BOOT_SEED}",
        "ledger": compute_global_ledger(),
        "exp1a": analyze_exp1a(),
        "exp1b": analyze_exp1b(),
        "exp2a": analyze_exp2a(),
        "exp2b": analyze_exp2b(),
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    (RESULTS_DIR / "summary_metrics_v2.json").write_text(text, encoding="utf-8")
    (RESULTS_DIR / "summary_metrics.json").write_text(text, encoding="utf-8")

    # Compact verified stdout report
    print("=== GLOBAL FORMAL LEDGER ===")
    print(json.dumps(summary["ledger"]["formal_totals"], indent=2))

    print("\n=== EXP 1A: HEAVY (n=32) vs STRICT EXACT-PROSE (n=20) Paired Clean-Raw ===")
    for j, d in summary["exp1a"]["judges"].items():
        h = d["tiers"]["heavy"]["paired_clean_minus_raw"]
        s = d["tiers"]["heavy_strict_exact_prose"]["paired_clean_minus_raw"]
        print(f"  {j:20s} | heavy32: {h['delta_orig_better']*100:+6.2f} pp CI={[round(x*100,2) for x in h['ci95_family']]} p={h['sign_flip_p_family']} | strict20: {s['delta_orig_better']*100:+6.2f} pp")

    print("\n=== EXP 1B: ALL 50 vs DIFF 17 vs IDENTICAL 33 NEGATIVE CONTROL ===")
    for j, d in summary["exp1b"]["judges"].items():
        a = d["all_50_pairs"]
        df = d["differing_17_pairs"]
        id33 = d["identical_33_negative_control"]
        print(f"  {j:20s} | all50={a['latex_half_credit_score']*100:5.1f}% CI={[round(x*100,1) for x in a['ci95_family']]} p={a['sign_flip_p_vs_50_family']} | diff17={df['latex_half_credit_score']*100:5.1f}% (W/T/L={df['latex_wins']}/{df['ties']}/{df['raw_wins']}) | ident33 pickX_as_orig={id33['forced_pick_X_as_orig_count']}/66")

    print("\n=== EXP 2A: MATCHED CORE100 (run=1) & FULL 200x2 (L1 vs L3) ===")
    n_c = summary["exp2a"]["_meta"]["n_common_core_all5_L0_to_L3"]
    for j, d in summary["exp2a"]["judges"].items():
        core_counts = d["matched_common_core_run1_correct"]
        d21 = d["paired_L2_minus_L1_core100"]
        d31 = d["paired_L3_minus_L1_full200"]
        l1 = d["full_200x2"]["ev_holistic"]
        l3 = d["full_200x2"]["card_anchored_rubric"]
        ch = l3["clean_source_split"]["human_cleaned"]["faithful_recall"]
        dc = l3["clean_source_split"]["deepseek_ctx"]["faithful_recall"]
        oor = l3["l3_integrity_audit"]["out_of_range_fe_citations"]
        print(f"  {j:20s} | c{n_c} L0/L1/L2/L3={core_counts['ctx_holistic']}/{core_counts['ev_holistic']}/{core_counts['ev_holistic_cot']}/{core_counts['card_anchored_rubric']} | L2-L1={d21['delta_acc']*100:+4.1f}pp | L3-L1={d31['delta_acc']*100:+5.2f}pp CI={[round(x*100,2) for x in d31['acc_ci95_family']]} | FA:{l1['false_acceptance_count']}->{l3['false_acceptance_count']}/320 FR:{l1['false_rejection_count']}->{l3['false_rejection_count']}/80 | clean(hum/ds)={ch*100:.0f}%/{dc*100:.0f}% | OOR_FE={oor}")

    print("\n=== EXP 2B: POSITION BIAS (X vs Y) & 3x3 SELF-PREFERENCE ===")
    for j, d in summary["exp2b"]["judges"].items():
        pb = d["position_bias_all_4_generators"]
        cr = summary["exp2b"]["cross_route_36_duplicate_prompts"][j]
        print(f"  {j:20s} | orig_X={pb['orig_id_when_orig_X']*100:5.1f}% vs orig_Y={pb['orig_id_when_orig_Y']*100:5.1f}% (gap={pb['orig_id_pos_gap_X_minus_Y']*100:+5.1f}pp) | dup36_bw_agree={cr['writing_agreement']*100:.1f}%")
    sp = summary["exp2b"]["balanced_3x3_self_preference"]
    print(f"  Balanced 3x3 (n={sp['n_complete_targets']}): same={sp['same_family_mean']*100:.2f}% vs cross={sp['cross_family_mean']*100:.2f}% | lift={sp['diagonal_lift']*100:+.2f}pp CI={[round(x*100,2) for x in sp['ci95_family']]} p={sp['sign_flip_p_family']}")


if __name__ == "__main__":
    main()
