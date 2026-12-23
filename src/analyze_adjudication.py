"""Analyze 100% exhaustive open-book adjudication of primary L1/L3 Exp 2A disagreements.

Reads data/adjudication_exp2a_26.json (covering 100% of the 26 Exp 2A instances
where GPT-6.2-Sol or Gemini-4-Neon disagreed with provisional construction labels under
L1 or L3 across runs s1/s2), validates completeness and allowed enums, summarizes the
root-cause taxonomy, and recomputes full 400-judgment primary L1 vs. L3 metrics with
20,000-draw 21-paper-family cluster bootstrap CIs under:
  1) Provisional construction labels (baseline),
  2) Adjudicated displayed-evidence labels (excluding ambiguous/conflicting cards),
  3) Adjudicated displayed-evidence labels (keeping ambiguous items provisional),
  4) Non-redacted items after exclusions,
  5) Restoring one disputed context draft after exclusions.

Usage:
  python src/analyze_adjudication.py --self-test
  python src/analyze_adjudication.py --input data/adjudication_exp2a_26.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import random
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results" / "exp2a"
MANIFEST_PATH = ROOT / "data" / "adjudication_exp2a_26_manifest.json"
OUT_PATH = ROOT / "results" / "adjudication_summary.json"

PRIMARY_JUDGES = ("gpt_6_2_sol", "gemini_4_neon")
PROTOCOLS = ("ev_holistic", "card_anchored_rubric")
LABELS = ("faithful", "unfaithful", "unverifiable")
VALID_CAUSES = {
    "construction_label_valid",
    "model_critique_valid_label_flawed",
    "window_truncation_true_in_paper",
    "card_internal_conflict_or_artifact",
    "genuinely_ambiguous",
}
VALID_VERDICTS = {"faithful", "unfaithful", "unverifiable", "exclude_ambiguous"}
BOOT_DRAWS = 20000
BOOT_SEED = 20261213


def load_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def macro_f1(pairs: list[tuple[str, str]]) -> float:
    f1s = []
    for lbl in LABELS:
        tp = sum(1 for g, p in pairs if g == lbl and p == lbl)
        fp = sum(1 for g, p in pairs if g != lbl and p == lbl)
        fn = sum(1 for g, p in pairs if g == lbl and p != lbl)
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return sum(f1s) / len(LABELS)


def family_bootstrap_diff(
    fam_obs: dict[str, list[tuple[float, float, float, float]]],
    draws: int = BOOT_DRAWS,
    seed: int = BOOT_SEED,
) -> tuple[float, list[float]]:
    """fam_obs[fam] = list of (num_l3, den_l3, num_l1, den_l1) per instance."""
    fams = sorted(fam_obs.keys())
    fam_sums = []
    tot_n3 = tot_d3 = tot_n1 = tot_d1 = 0.0
    for f in fams:
        n3 = sum(x[0] for x in fam_obs[f])
        d3 = sum(x[1] for x in fam_obs[f])
        n1 = sum(x[2] for x in fam_obs[f])
        d1 = sum(x[3] for x in fam_obs[f])
        fam_sums.append((n3, d3, n1, d1))
        tot_n3 += n3
        tot_d3 += d3
        tot_n1 += n1
        tot_d1 += d1
    point = (tot_n3 / tot_d3 - tot_n1 / tot_d1) if (tot_d3 > 0 and tot_d1 > 0) else 0.0
    rng = random.Random(seed)
    k = len(fam_sums)
    boots = []
    for _ in range(draws):
        bn3 = bd3 = bn1 = bd1 = 0.0
        for _ in range(k):
            n3, d3, n1, d1 = fam_sums[rng.randrange(k)]
            bn3 += n3
            bd3 += d3
            bn1 += n1
            bd1 += d1
        if bd3 > 0 and bd1 > 0:
            boots.append(bn3 / bd3 - bn1 / bd1)
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots))]
    return point, [lo, hi]


def family_test(contributions: dict[str, int]) -> dict:
    """Two-sided exact test, flipping both paired runs together within paper."""
    nz = {f: v for f, v in contributions.items() if v}
    values = list(nz.values())
    observed = abs(sum(values))
    extreme = sum(
        abs(sum(a * b for a, b in zip(signs, values))) >= observed
        for signs in itertools.product((-1, 1), repeat=len(values))
    )
    return {
        "family_contributions": values,
        "nonzero_family_ids": list(nz),
        "n_nonzero_families": len(values),
        "exact_sign_flip_p": extreme / (1 << len(values)),
    }


def score_under_labels(
    instances: dict[str, dict],
    preds: dict[tuple[str, str, str, str], str],
    label_map: dict[str, str | None],
) -> dict:
    all_fams = sorted({inst["family_id"] for inst in instances.values()})
    active_ids = [iid for iid, lbl in label_map.items() if lbl is not None]
    out = {"n_active_instances": len(active_ids), "n_excluded_instances": len(instances) - len(active_ids), "judges": {}}

    deltas = {}
    for j in PRIMARY_JUDGES:
        jres = {}
        deltas[j] = dict.fromkeys(all_fams, 0)
        for proto in PROTOCOLS:
            pairs = []
            fa_num = fa_den = fr_num = fr_den = conf_ru = 0
            for iid in active_ids:
                g = label_map[iid]
                for run in ("s1", "s2"):
                    p = preds[(j, iid, proto, run)]
                    pairs.append((g, p))
                    if g in ("unfaithful", "unverifiable"):
                        fa_den += 1
                        if p == "faithful":
                            fa_num += 1
                    if g == "faithful":
                        fr_den += 1
                        if p != "faithful":
                            fr_num += 1
                    if (g == "unfaithful" and p == "unverifiable") or (g == "unverifiable" and p == "unfaithful"):
                        conf_ru += 1
            correct = sum(1 for g, p in pairs if g == p)
            n = len(pairs)
            jres[proto] = {
                "correct": correct,
                "total": n,
                "accuracy": round(correct / n, 6) if n else 0.0,
                "macro_f1": round(macro_f1(pairs), 6),
                "fa_count": fa_num,
                "fa_denom": fa_den,
                "fa_rate": round(fa_num / fa_den, 6) if fa_den else 0.0,
                "fr_count": fr_num,
                "fr_denom": fr_den,
                "fr_rate": round(fr_num / fr_den, 6) if fr_den else 0.0,
                "reject_abstain_confusion": conf_ru,
            }

        # Paper-family cluster bootstrap for L3 - L1 accuracy & FA
        acc_fams = {f: [] for f in all_fams}
        fa_fams = {f: [] for f in all_fams}
        for iid in active_ids:
            f = instances[iid]["family_id"]
            g = label_map[iid]
            c1 = sum(1 for run in ("s1", "s2") if preds[(j, iid, "ev_holistic", run)] == g) / 2.0
            c3 = sum(1 for run in ("s1", "s2") if preds[(j, iid, "card_anchored_rubric", run)] == g) / 2.0
            deltas[j][f] += int(2 * (c3 - c1))
            acc_fams[f].append((c3, 1.0, c1, 1.0))
            if g in ("unfaithful", "unverifiable"):
                f1 = sum(1 for run in ("s1", "s2") if preds[(j, iid, "ev_holistic", run)] == "faithful") / 2.0
                f3 = sum(1 for run in ("s1", "s2") if preds[(j, iid, "card_anchored_rubric", run)] == "faithful") / 2.0
                fa_fams[f].append((f3, 1.0, f1, 1.0))

        d_acc, ci_acc = family_bootstrap_diff(acc_fams)
        d_fa, ci_fa = family_bootstrap_diff(fa_fams)
        jres["l3_minus_l1"] = {
            **family_test(deltas[j]),
            "delta_accuracy_pp": round(100 * d_acc, 2),
            "ci95_accuracy_pp": [round(100 * ci_acc[0], 2), round(100 * ci_acc[1], 2)],
            "delta_fa_pp": round(100 * d_fa, 2),
            "ci95_fa_pp": [round(100 * ci_fa[0], 2), round(100 * ci_fa[1], 2)],
        }
        out["judges"][j] = jres

    gpt, gemini = PRIMARY_JUDGES
    interaction = {f: deltas[gemini][f] - deltas[gpt][f] for f in all_fams}
    out["judge_rubric_interaction"] = {
        "contrast": "Gemini (L3-L1) minus GPT (L3-L1), in correct calls",
        "delta_accuracy_pp": round(100 * sum(interaction.values()) / (2 * len(active_ids)), 2),
        **family_test(interaction),
    }
    return out


def analyze_records(records: list[dict], expected_ids: list[str]) -> dict:
    instances = {r["instance_id"]: r for r in load_jsonl(DATA_DIR / "exp2a_instances_200.jsonl")}
    preds = {}
    for j in PRIMARY_JUDGES:
        for r in load_jsonl(RES_DIR / f"{j}.jsonl"):
            if r.get("status") != "ok":
                continue
            parts = r["call_id"].split("|")
            if parts[2] in PROTOCOLS:
                preds[(j, parts[1], parts[2], parts[3])] = (r.get("parsed") or {}).get("verdict")

    rec_by_id = {}
    for r in records:
        iid = r.get("instance_id")
        if iid in rec_by_id:
            raise ValueError(f"Duplicate adjudication record: {iid}")
        rec_by_id[iid] = r

    missing = [iid for iid in expected_ids if iid not in rec_by_id]
    if missing:
        raise ValueError(f"Missing adjudication IDs: {missing}")

    incomplete = []
    for iid in expected_ids:
        r = rec_by_id[iid]
        if r.get("cause") not in VALID_CAUSES or r.get("adjudicated_displayed_verdict") not in VALID_VERDICTS:
            incomplete.append(iid)
    if incomplete:
        raise ValueError(f"Incomplete or invalid enum on {len(incomplete)} items: {incomplete[:5]}")

    cause_all = Counter(rec_by_id[iid]["cause"] for iid in expected_ids)
    cause_by_part = {
        "non_redacted_13": Counter(
            rec_by_id[iid]["cause"]
            for iid in expected_ids
            if instances[iid]["arm"] != "missing_evidence_unverifiable"
        ),
        "redacted_13": Counter(
            rec_by_id[iid]["cause"]
            for iid in expected_ids
            if instances[iid]["arm"] == "missing_evidence_unverifiable"
        ),
    }
    cause_by_arm = {}
    for iid in expected_ids:
        arm = instances[iid]["arm"]
        cause_by_arm.setdefault(arm, Counter())[rec_by_id[iid]["cause"]] += 1

    # Build label maps
    prov_labels = {iid: inst["gold_verdict"] for iid, inst in instances.items()}
    adj_excl = dict(prov_labels)
    adj_keep_ambig = dict(prov_labels)
    label_changes = []

    for iid in expected_ids:
        v = rec_by_id[iid]["adjudicated_displayed_verdict"]
        gold = instances[iid]["gold_verdict"]
        if v == "exclude_ambiguous":
            adj_excl[iid] = None
            adj_keep_ambig[iid] = gold
            label_changes.append({"instance_id": iid, "arm": instances[iid]["arm"], "from": gold, "to": "exclude_ambiguous", "cause": rec_by_id[iid]["cause"]})
        else:
            adj_excl[iid] = v
            adj_keep_ambig[iid] = v
            if v != gold:
                label_changes.append({"instance_id": iid, "arm": instances[iid]["arm"], "from": gold, "to": v, "cause": rec_by_id[iid]["cause"]})

    def counts(ids):
        return {
            "n_items": len(ids),
            "n_construction_label_valid": sum(rec_by_id[i]["cause"] == "construction_label_valid" for i in ids),
            "n_verdict_unchanged": sum(adj_excl[i] == prov_labels[i] for i in ids),
            "n_verdict_revised": sum(adj_excl[i] not in (None, prov_labels[i]) for i in ids),
            "n_excluded": sum(adj_excl[i] is None for i in ids),
        }

    redacted = {i for i, x in instances.items() if x["arm"] == "missing_evidence_unverifiable"}
    non_redacted = {i: None if i in redacted else v for i, v in adj_excl.items()}
    flip = "e2a_clean_ctx_717a3b3c5dae-04"
    restored = {**adj_excl, flip: prov_labels[flip]}
    notation = [i for i, x in instances.items()
                if x["arm"] == "notation_corrupt" and adj_excl[i] == prov_labels[i]]
    return {
        "adjudication_counts": {
            **counts(expected_ids),
            "redacted": counts(redacted.intersection(expected_ids)),
        },
        "retained_construction_notation": {
            "n_active_instances": len(notation),
            "judges": {
                j: {proto: {
                    "correct": sum(preds[j, i, proto, run] == prov_labels[i]
                                   for i in notation for run in ("s1", "s2")),
                    "total": 2 * len(notation),
                } for proto in PROTOCOLS}
                for j in PRIMARY_JUDGES
            },
        },
        "scope": {
            "total_exp2a_instances": len(instances),
            "exhaustive_primary_l1_or_l3_disagreements": len(expected_ids),
            "unanimous_agreed_not_readjudicated": len(instances) - len(expected_ids),
            "note": "100% census of all Exp 2A items where GPT-6.2-Sol or Gemini-4-Neon disagreed with provisional construction labels under L1 or L3 (contains 100% of all 12 L1<->L3 verdict flips).",
        },
        "taxonomy": {
            "all_26": dict(cause_all),
            "by_part": {k: dict(v) for k, v in cause_by_part.items()},
            "by_arm": {k: dict(v) for k, v in cause_by_arm.items()},
            "n_label_changed_or_excluded": len(label_changes),
            "changes": label_changes,
        },
        "scoring": {
            "provisional_construction": score_under_labels(instances, preds, prov_labels),
            "adjudicated_displayed_excl_ambiguous": score_under_labels(instances, preds, adj_excl),
            "adjudicated_displayed_keep_ambiguous_as_prov": score_under_labels(instances, preds, adj_keep_ambig),
            "adjudicated_non_redacted_excl_ambiguous": score_under_labels(instances, preds, non_redacted),
            "adjudicated_restore_single_flip_717a3b3c5dae_04": score_under_labels(instances, preds, restored),
        },
    }


def self_test() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected = manifest["instance_ids"]
    instances = {r["instance_id"]: r for r in load_jsonl(DATA_DIR / "exp2a_instances_200.jsonl")}
    # Synthetic test: 1 window truncation, 1 card conflict, rest construction_label_valid
    synth = []
    for i, iid in enumerate(expected):
        gold = instances[iid]["gold_verdict"]
        if i == 0:
            synth.append({"instance_id": iid, "cause": "window_truncation_true_in_paper", "adjudicated_displayed_verdict": "unverifiable"})
        elif i == 1:
            synth.append({"instance_id": iid, "cause": "card_internal_conflict_or_artifact", "adjudicated_displayed_verdict": "exclude_ambiguous"})
        else:
            synth.append({"instance_id": iid, "cause": "construction_label_valid", "adjudicated_displayed_verdict": gold})
    res = analyze_records(synth, expected)
    assert res["scoring"]["provisional_construction"]["judges"]["gpt_6_2_sol"]["ev_holistic"]["correct"] == 362
    assert res["scoring"]["provisional_construction"]["judges"]["gpt_6_2_sol"]["card_anchored_rubric"]["correct"] == 359
    assert res["scoring"]["provisional_construction"]["judges"]["gemini_4_neon"]["ev_holistic"]["correct"] == 376
    assert res["scoring"]["provisional_construction"]["judges"]["gemini_4_neon"]["card_anchored_rubric"]["correct"] == 384
    assert res["scoring"]["adjudicated_displayed_excl_ambiguous"]["n_active_instances"] == 199
    assert res["taxonomy"]["n_label_changed_or_excluded"] == 2
    print("[PASS] analyze_adjudication.py self-test passed (baseline 362->359 / 376->384 exact match).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--input", type=pathlib.Path, default=ROOT / "data" / "adjudication_exp2a_26.json")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    res = analyze_records(payload.get("records") or [], manifest["instance_ids"])
    OUT_PATH.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT_PATH}")
    print(json.dumps(res["taxonomy"], indent=2, ensure_ascii=False))
    for mode, block in res["scoring"].items():
        print(f"=== {mode} (active={block['n_active_instances']}) ===")
        for j, d in block["judges"].items():
            l1, l3, df = d["ev_holistic"], d["card_anchored_rubric"], d["l3_minus_l1"]
            print(
                f"  {j:14s} | acc {l1['correct']}/{l1['total']}->{l3['correct']}/{l3['total']} "
                f"(Δ={df['delta_accuracy_pp']:+.2f} pp CI={df['ci95_accuracy_pp']}) | "
                f"FA {l1['fa_count']}->{l3['fa_count']}/{l1['fa_denom']} | FR {l1['fr_count']}->{l3['fr_count']}/{l1['fr_denom']}"
            )


if __name__ == "__main__":
    main()
