"""Export 100% of report-cited derived statistics to results/report_numbers.json.

Closes the reproducibility gap between summary_metrics_v2.json and derived statistics
reported in the paper (per-arm corruption breakdowns, 7-pair identical-candidate
redactions, GPT-Gemini 2x2 self-preference sensitivity, citation-index denominators,
full cross-stage nominal cost ledger, contamination same-target controls, and
exhaustive 26-item L1/L3 disagreement counts).
"""
from __future__ import annotations

import itertools
import json
import pathlib
import re
from collections import Counter

if __package__:
    from .analyze_results import orig_win_score, prose_words, split_ok_err
else:
    from analyze_results import orig_win_score, prose_words, split_ok_err

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
OUT_PATH = RES_DIR / "report_numbers.json"

PRIMARY_JUDGES = ("gpt_6_2_sol", "gemini_4_neon")
ALL_JUDGES = ("gpt_6_2_sol", "gemini_4_neon", "deepseek_flash_low", "deepseek_flash", "deepseek_flash_max")


def load_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def exact_sign_flip_p(family_deltas: list[float]) -> float:
    nz = [x for x in family_deltas if abs(x) > 1e-12]
    k = len(nz)
    if k == 0:
        return 1.0
    if k > 21:
        raise ValueError(f"More than 21 paper families: {k}")
    obs = abs(sum(nz))
    ge = 0
    total = 1 << k
    for signs in itertools.product((-1, 1), repeat=k):
        if abs(sum(s * v for s, v in zip(signs, nz))) >= obs - 1e-12:
            ge += 1
    return ge / total


def matched_prose() -> dict:
    differing = {}
    for row in load_jsonl(DATA_DIR / "exp1b_pairs_50.jsonl"):
        c = row["candidates"]
        raw, tex = c["qwen9b_raw_lora"], c["qwen9b_latex_lora"]
        if raw != tex:
            differing[row["target_id"]] = prose_words(raw) == prose_words(tex)
    matched = sorted(t for t, same in differing.items() if same)
    judges = {}
    for judge in ALL_JUDGES:
        calls, _ = split_ok_err(load_jsonl(RES_DIR / "exp1b" / f"{judge}.jsonl"))
        scores = {(c["meta"]["target_id"], c["meta"]["order"]):
                  orig_win_score(c["parsed"]["better_written"], c["meta"]["latex_side"])
                  for c in calls}
        values = [scores[t, order] for t in matched for order in ("LR", "RL")]
        judges[judge] = {"latex_lora_score": sum(values), "n_calls": len(values)}
    return {"n_differing_pairs": len(differing), "n_prose_changed": len(differing) - len(matched),
            "n_matched": len(matched), "target_ids": matched, "judges": judges}


def artifact_sensitivity(candidates, scores, tri) -> dict:
    # Only the balanced generators enter this contrast. F1-score is a metric.
    markers = {}
    for tid, row in candidates.items():
        hits = {m for g in tri for m in re.findall(
            r"\bF\d+\b(?!-score\b)", row["generations"][g]["text"])}
        if hits:
            markers[tid] = sorted(hits)

    def lift(ids):
        # Two orders, half-credit ties. Scale by 24 to enumerate exact integer sums.
        fam = Counter()
        for tid in ids:
            for j in tri:
                for g in tri:
                    cells = scores[j, g, tid]
                    if len(cells) != 2:
                        raise ValueError(f"Incomplete orders for {tid}, {j}, {g}")
                    fam[candidates[tid]["family_id"]] += (2 if j == g else -1) * int(2 * sum(cells))
        return {"n_targets": len(ids), "n_families": len(fam),
                "diagonal_lift_pp": 100 * sum(fam.values()) / (24 * len(ids)),
                "n_nonzero_families": sum(v != 0 for v in fam.values()),
                "exact_sign_flip_p": exact_sign_flip_p(list(fam.values()))}

    return {"excluded_target_ids": sorted(markers), "markers_by_target": markers,
            "baseline": lift(candidates), **lift(candidates.keys() - markers.keys())}


def main() -> None:
    s = json.loads((RES_DIR / "summary_metrics_v2.json").read_text(encoding="utf-8"))
    inst_list = load_jsonl(DATA_DIR / "exp2a_instances_200.jsonl")
    inst = {r["instance_id"]: r for r in inst_list}

    # 1. Per-arm L1 -> L3 primary breakdown + 4-family exact sign-flip tests
    per_arm = {}
    primary_sign_flip = {}
    dis_l13 = set()
    flips = set()
    citation_audit = {"total_supported_checks": 0, "supported_without_parseable_fe": 0, "by_judge": {}}

    for j in ALL_JUDGES:
        recs = [r for r in load_jsonl(RES_DIR / "exp2a" / f"{j}.jsonl") if r.get("status") == "ok"]
        sup_tot = sup_no_fe = invalid_e = invalid_e_calls = empty_claim_calls = 0
        invalid_e_insts = set()
        for r in recs:
            cid = r["call_id"].split("|")
            iid, proto = cid[1], cid[2]
            if proto != "card_anchored_rubric":
                continue
            p = r.get("parsed") or {}
            claims = p.get("claim_checks") or []
            if len(claims) == 0:
                empty_claim_calls += 1
            eqs = (inst[iid].get("card") or {}).get("equations") or []
            call_has_bad_e = False
            for c in claims:
                st = str(c.get("status", "")).lower()
                ref = str(c.get("evidence_ref", ""))
                if st == "supported":
                    sup_tot += 1
                    if not re.search(r"\b[FE]\d+\b", ref):
                        sup_no_fe += 1
                for m in re.finditer(r"\bE(\d+)\b", ref):
                    if int(m.group(1)) > len(eqs):
                        invalid_e += 1
                        call_has_bad_e = True
            if call_has_bad_e:
                invalid_e_calls += 1
                invalid_e_insts.add(iid)
        citation_audit["total_supported_checks"] += sup_tot
        citation_audit["supported_without_parseable_fe"] += sup_no_fe
        citation_audit["by_judge"][j] = {
            "supported_checks": sup_tot,
            "supported_without_parseable_fe": sup_no_fe,
            "invalid_e_refs": invalid_e,
            "invalid_e_calls": invalid_e_calls,
            "invalid_e_instances": sorted(invalid_e_insts),
            "empty_claim_list_calls": empty_claim_calls,
        }

    citation_audit["supported_without_parseable_fe_pct"] = round(
        100.0 * citation_audit["supported_without_parseable_fe"] / citation_audit["total_supported_checks"], 4
    )

    for j in PRIMARY_JUDGES:
        by_arm = {}
        pred_map = {}
        for r in load_jsonl(RES_DIR / "exp2a" / f"{j}.jsonl"):
            if r.get("status") != "ok":
                continue
            cid = r["call_id"].split("|")
            iid, proto, run = cid[1], cid[2], cid[3]
            if proto not in ("ev_holistic", "card_anchored_rubric"):
                continue
            pred = (r.get("parsed") or {}).get("verdict")
            pred_map[(iid, proto, run)] = pred
            arm = inst[iid]["arm"]
            gold = inst[iid]["gold_verdict"]
            by_arm.setdefault(arm, {"L1_correct": 0, "L3_correct": 0, "n": 0})
            if proto == "ev_holistic":
                by_arm[arm]["n"] += 1
                if pred == gold:
                    by_arm[arm]["L1_correct"] += 1
            else:
                if pred == gold:
                    by_arm[arm]["L3_correct"] += 1
            if pred != gold:
                dis_l13.add(iid)
        for iid in inst:
            for run in ("s1", "s2"):
                if pred_map[(iid, "ev_holistic", run)] != pred_map[(iid, "card_anchored_rubric", run)]:
                    flips.add(iid)
        per_arm[j] = dict(sorted(by_arm.items()))

        # Family-level L3 - L1 accuracy & FA sign-flip tests
        fam_acc = {}
        fam_fa = {}
        for iid, row in inst.items():
            f = row["family_id"]
            g = row["gold_verdict"]
            d_acc = sum(
                (1 if pred_map[(iid, "card_anchored_rubric", r)] == g else 0)
                - (1 if pred_map[(iid, "ev_holistic", r)] == g else 0)
                for r in ("s1", "s2")
            ) / 2.0
            fam_acc[f] = fam_acc.get(f, 0.0) + d_acc
            if g in ("unfaithful", "unverifiable"):
                d_fa = sum(
                    (1 if pred_map[(iid, "card_anchored_rubric", r)] == "faithful" else 0)
                    - (1 if pred_map[(iid, "ev_holistic", r)] == "faithful" else 0)
                    for r in ("s1", "s2")
                ) / 2.0
                fam_fa[f] = fam_fa.get(f, 0.0) + d_fa
        primary_sign_flip[j] = {
            "accuracy_nonzero_families": sum(1 for v in fam_acc.values() if abs(v) > 1e-12),
            "accuracy_exact_sign_flip_p": round(exact_sign_flip_p(list(fam_acc.values())), 6),
            "fa_nonzero_families": sum(1 for v in fam_fa.values() if abs(v) > 1e-12),
            "fa_exact_sign_flip_p": round(exact_sign_flip_p(list(fam_fa.values())), 6),
        }

    # 2. 7-pair identical-candidate redacted subset
    clean_h = {r["target_id"]: r["instance_id"] for r in inst_list if r["arm"] == "clean_faithful" and r["source_origin"] == "human_cleaned"}
    red_map = {r["target_id"]: r["instance_id"] for r in inst_list if r["arm"] == "missing_evidence_unverifiable"}
    shared7 = sorted(t for t in red_map if t in clean_h and inst[red_map[t]]["candidate_text"] == inst[clean_h[t]]["candidate_text"])
    shared7_res = {"n_pairs": len(shared7), "n_families": len({inst[red_map[t]]["family_id"] for t in shared7}), "target_ids": shared7, "judges": {}}
    for j in PRIMARY_JUDGES:
        pm = {}
        for r in load_jsonl(RES_DIR / "exp2a" / f"{j}.jsonl"):
            if r.get("status") == "ok":
                c = r["call_id"].split("|")
                pm[(c[1], c[2], c[3])] = (r.get("parsed") or {}).get("verdict")
        shared7_res["judges"][j] = {
            "full_l1_accept": sum(1 for t in shared7 for sfx in ("s1", "s2") if pm[(clean_h[t], "ev_holistic", sfx)] == "faithful"),
            "full_l3_accept": sum(1 for t in shared7 for sfx in ("s1", "s2") if pm[(clean_h[t], "card_anchored_rubric", sfx)] == "faithful"),
            "redacted_l1_abstain": sum(1 for t in shared7 for sfx in ("s1", "s2") if pm[(red_map[t], "ev_holistic", sfx)] == "unverifiable"),
            "redacted_l3_abstain": sum(1 for t in shared7 for sfx in ("s1", "s2") if pm[(red_map[t], "card_anchored_rubric", sfx)] == "unverifiable"),
            "denom": 2 * len(shared7),
        }

    # 3. GPT-Gemini 2x2 self-preference sensitivity
    e2b_cand = {r["target_id"]: r for r in load_jsonl(DATA_DIR / "exp2b_candidates_40.jsonl")}
    e2b_scores = {}
    seen_orders = set()
    tri = (*PRIMARY_JUDGES, "deepseek_flash")
    for j in tri:
        calls, _ = split_ok_err(load_jsonl(RES_DIR / "exp2b" / f"{j}.jsonl"))
        for r in calls:
            meta = r.get("meta") or {}
            tid = meta.get("target_id") or r["call_id"].split("|")[1]
            gen = meta.get("generator") or r["call_id"].split("|")[2]
            order = meta.get("order") or r["call_id"].split("|")[3]
            if gen not in tri:
                continue
            bw = (r.get("parsed") or {}).get("better_written")
            key = (j, gen, tid, order)
            if order not in ("OG", "GO") or key in seen_orders or bw not in ("X", "Y", "tie"):
                raise ValueError(f"Invalid balanced cell: {key}")
            seen_orders.add(key)
            score = orig_win_score(bw, "Y" if order == "OG" else "X")
            e2b_scores.setdefault((j, gen, tid), []).append(score)
    fam_2x2 = {}
    diffs_2x2 = []
    for tid, row in e2b_cand.items():
        w_gg = sum(e2b_scores[("gpt_6_2_sol", "gpt_6_2_sol", tid)]) / 2.0
        w_gm = sum(e2b_scores[("gpt_6_2_sol", "gemini_4_neon", tid)]) / 2.0
        w_mg = sum(e2b_scores[("gemini_4_neon", "gpt_6_2_sol", tid)]) / 2.0
        w_mm = sum(e2b_scores[("gemini_4_neon", "gemini_4_neon", tid)]) / 2.0
        d = 0.5 * (w_gg + w_mm) - 0.5 * (w_gm + w_mg)
        diffs_2x2.append(d)
        fam = row["family_id"]
        fam_2x2[fam] = fam_2x2.get(fam, 0.0) + d
    lift_2x2 = sum(diffs_2x2) / len(diffs_2x2)

    # 4. Full cross-stage nominal cost ledger
    formal_usd = s["ledger"]["formal_totals"]["cost_usd"]
    smoke_usd = sum(
        float(r.get("cost_usd") or 0.0)
        for p in sorted((RES_DIR / "smoke").glob("*.jsonl"))
        for r in load_jsonl(p)
    ) if (RES_DIR / "smoke").exists() else 0.0
    gen_usd = sum(
        float(v.get("cost_usd") or 0.0)
        for row in e2b_cand.values()
        for v in (row.get("generations") or {}).values()
        if isinstance(v, dict)
    )
    contam = json.loads((RES_DIR / "contamination" / "summary.json").read_text(encoding="utf-8"))
    contam_usd = sum(float(v.get("cost_usd") or 0.0) for v in contam["models"].values())
    probe_items = load_jsonl(RES_DIR / "contamination" / "probe_items_42.jsonl")
    orig_tgts = {r["target_id"] for r in probe_items if r.get("arm") == "original_arxiv"}
    ctrl_shared = sum(1 for r in probe_items if r.get("arm") != "original_arxiv" and r.get("target_id") in orig_tgts)

    # 5. Exp 1A minimal-artifact negative controls
    exp1a_minimal = {
        j: {
            "delta_pp": round(100 * s["exp1a"]["judges"][j]["tiers"]["minimal_control"]["paired_clean_minus_raw"]["delta_orig_better"], 2),
            "ci95_pp": [round(100 * x, 2) for x in s["exp1a"]["judges"][j]["tiers"]["minimal_control"]["paired_clean_minus_raw"]["ci95_family"]],
            "sign_flip_p": round(s["exp1a"]["judges"][j]["tiers"]["minimal_control"]["paired_clean_minus_raw"]["sign_flip_p_family"], 4),
        }
        for j in ALL_JUDGES
    }

    payload = {
        "exp1b_prose_matched_4pairs": matched_prose(),
        "exp2b_artifact_exclusion_sensitivity": artifact_sensitivity(e2b_cand, e2b_scores, tri),
        "exp2a_primary_per_arm": per_arm,
        "exp2a_primary_sign_flip": primary_sign_flip,
        "exp2a_exhaustive_disagreements": {
            "n_l1_or_l3_union": len(dis_l13),
            "n_l1_l3_flips": len(flips),
            "flips_subset_of_union": flips.issubset(dis_l13),
        },
        "exp2a_shared7_redaction": shared7_res,
        "exp2a_l3_citation_audit": citation_audit,
        "exp2b_gpt_gemini_2x2_self_preference": {
            "n_targets": len(diffs_2x2),
            "diagonal_lift_pp": round(100 * lift_2x2, 4),
            "nonzero_families": sum(1 for v in fam_2x2.values() if abs(v) > 1e-12),
            "exact_sign_flip_p": round(exact_sign_flip_p(list(fam_2x2.values())), 6),
        },
        "exp1a_minimal_control": exp1a_minimal,
        "contamination_same_target_controls": {"shared_target_controls": ctrl_shared, "total_controls": 21},
        "cost_ledger_usd": {
            "formal_8100": round(formal_usd, 4),
            "smoke": round(smoke_usd, 4),
            "exp2b_generation": round(gen_usd, 4),
            "contamination_126": round(contam_usd, 4),
            "total_recorded": round(formal_usd + smoke_usd + gen_usd + contam_usd, 4),
        },
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT_PATH}")
    print("COST_LEDGER:", payload["cost_ledger_usd"])
    print("2x2_SELF_PREF:", payload["exp2b_gpt_gemini_2x2_self_preference"])
    print("CITATION_AUDIT:", {k: v for k, v in citation_audit.items() if k != "by_judge"})
    print("SHARED7:", shared7_res["judges"])
    print("DISAGREE:", payload["exp2a_exhaustive_disagreements"])


if __name__ == "__main__":
    main()
