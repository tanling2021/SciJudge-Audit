"""Task-separated Exp 3 human evaluation analyzer with uniform schema and quality checks.

--self-test uses in-memory synthetic inputs only. --unlock is reserved for locked
collection. Only cohort-level statistics leave the ignored private directory.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from statistics import mean, median
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
HUMAN_DIR = ROOT / "human_eval"
RESULTS_DIR = ROOT / "results"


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
        return None
    return (po - pe) / (1.0 - pe)


def quadratic_weighted_kappa(y1: list[int], y2: list[int], min_r: int = 1, max_r: int = 5) -> float | None:
    assert len(y1) == len(y2)
    n = len(y1)
    if n == 0:
        return None
    k = max_r - min_r + 1
    O = [[0] * k for _ in range(k)]
    h1, h2 = [0] * k, [0] * k
    for a, b in zip(y1, y2):
        ia, ib = a - min_r, b - min_r
        if 0 <= ia < k and 0 <= ib < k:
            O[ia][ib] += 1
            h1[ia] += 1
            h2[ib] += 1
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / ((k - 1) ** 2)
            e_ij = (h1[i] * h2[j]) / n
            num += w * O[i][j]
            den += w * e_ij
    if den < 1e-12:
        return None
    return 1.0 - (num / den)


def spearman_rho(x: list[float], y: list[float]) -> float | None:
    assert len(x) == len(y)
    n = len(x)
    if n < 2:
        return None

    def rankdata(vals: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for t in range(i, j + 1):
                ranks[order[t]] = avg_r
            i = j + 1
        return ranks

    rx, ry = rankdata(x), rankdata(y)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx < 1e-12 or vy < 1e-12:
        return None
    return cov / math.sqrt(vx * vy)


def raw_agree(y1: list[Any], y2: list[Any]) -> float | None:
    if not y1:
        return None
    return sum(1 for a, b in zip(y1, y2) if a == b) / len(y1)


def r4(x: float | None) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(x, 4)


ERROR_TYPES = {
    "faithful": ("none",),
    "unfaithful": ("coarse_hallucination", "modality_flip", "notation_corrupt", "unsupported_claim"),
    "unverifiable": ("missing_evidence",),
}
ALL_ERRORS = tuple(e for group in ERROR_TYPES.values() for e in group)
PROTOCOLS = ("ctx_holistic", "ev_holistic", "ev_holistic_cot", "card_anchored_rubric")
PAIR_FIELDS = ("better_written", "original_guess")
GAP_THRESHOLD_S = 10


def timing_metadata(records: list) -> dict:
    """Last edits in time order, irrespective of display order or correctness."""
    timestamps = []
    for rec in records:
        stamp = rec.get("updated_at") if isinstance(rec, dict) else None
        if not isinstance(stamp, str):
            continue
        try:
            t = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            if t.tzinfo is not None:
                timestamps.append(t.astimezone(timezone.utc))
        except (ValueError, OverflowError):
            continue
    timestamps.sort()
    gaps = [(b - a).total_seconds() for a, b in zip(timestamps, timestamps[1:])]
    mid = median(gaps) if gaps else None
    return {
        "n_gaps": len(gaps),
        "median_inter_item_gap_s": r4(mid),
        "pct_gaps_lt_10s": r4(100 * mean(g < GAP_THRESHOLD_S for g in gaps)) if gaps else None,
        "timing_risk": mid is not None and mid < GAP_THRESHOLD_S,
    }


def validate_human_pack(payload: dict, key_map: dict, pack_manifest: dict | None = None,
                        *, expected_pack_id: str | None = None) -> dict:
    """Count every submitted row once. Neither copy of a duplicate can be scored.

    The full-sample view includes logically inconsistent but otherwise scorable
    responses. Missing, ill-typed or ambiguous records stay in the private audit
    trail and denominators. A timing warning never invalidates a record.
    """
    issues = []
    pack_id = expected_pack_id or payload.get("pack_id")
    pack_ok = expected_pack_id is None or payload.get("pack_id") == expected_pack_id
    if not pack_ok:
        issues.append("Pack ID differs from expected export")
    records = payload.get("annotations")
    if not isinstance(records, list):
        issues.append("Missing or malformed annotations list")
        records = []

    declared = payload.get("total_items")
    if pack_manifest is not None:
        ids = pack_manifest.get(pack_id) if isinstance(pack_id, str) else None
        if (not isinstance(ids, list) or not ids or
                not all(isinstance(b, str) and b in key_map for b in ids) or len(set(ids)) != len(ids)):
            raise ValueError("Missing or inconsistent membership in pack manifest")
        expected = set(ids)
    else:
        # A short pack is a subset of the full key map. Without the manifest
        # only universe membership and the exported total can be verified.
        expected = set(key_map)
    short_fallback = pack_manifest is None and pack_id == "classmate_15"
    expected_count = len(expected)
    if short_fallback and type(declared) is int and 0 < declared <= len(expected):
        expected_count = declared
    if declared is not None and (type(declared) is not int or declared != expected_count):
        issues.append("Invalid declared total_items")
    if len(records) != expected_count:
        issues.append(f"Expected {expected_count} rows, received {len(records)}")
    if "completed_items" in payload and (type(payload["completed_items"]) is not int
                                         or payload["completed_items"] != expected_count):
        issues.append("Incomplete or inconsistent completed_items")

    counts = Counter(r["blind_id"] for r in records
                     if isinstance(r, dict) and isinstance(r.get("blind_id"), str))
    seen = expected.intersection(counts)
    missing = max(0, expected_count - len(seen))
    if missing:
        issues.append(f"Missing {missing} expected IDs")
    scorable, valid = {}, {}
    for i, rec in enumerate(records, 1):
        b = rec.get("blind_id") if isinstance(rec, dict) else None
        if not isinstance(b, str) or not b or b not in expected:
            issues.append(f"Row {i}: unknown or out-of-pack blind_id")
            continue
        if counts[b] > 1:
            issues.append(f"Row {i}: duplicate blind_id {b}")
            continue
        if not pack_ok or rec.get("incomplete"):
            issues.append(f"{b}: incomplete or wrong pack")
            continue
        mode = key_map[b]["mode"]
        bad = []
        if mode == "single":
            v, e = rec.get("verdict"), rec.get("error_type")
            if not isinstance(v, str) or v not in ERROR_TYPES:
                bad.append("verdict")
            if e not in ALL_ERRORS:
                bad.append("error_type")
            for field in ("faithfulness_score", "writing_quality_score"):
                if type(rec.get(field)) is not int or not 1 <= rec[field] <= 5:
                    bad.append(field)
        elif mode == "pairwise":
            if rec.get("better_written") not in ("X", "Y", "tie"):
                bad.append("better_written")
            if rec.get("original_guess") not in ("X", "Y"):
                bad.append("original_guess")
            if not isinstance(rec.get("formatting_influenced"), bool):
                bad.append("formatting_influenced")
        else:
            raise ValueError("Unrecognized key-map mode")
        if bad:
            issues.append(f"{b}: invalid {', '.join(bad)}")
            continue
        scorable[b] = rec
        if mode == "single" and e not in ERROR_TYPES[v]:
            issues.append(f"{b}: verdict/error_type conflict ({v}/{e})")
            continue
        valid[b] = rec

    n, conflicts = len(records), len(records) - len(valid)
    timing = timing_metadata(records)
    return {
        "annotator": payload.get("annotator"), "pack_id": pack_id, "issues": issues,
        "all_records": records, "scorable_records": scorable, "valid_records": valid, "by_id": valid,
        "n_total": n, "n_expected": expected_count, "n_missing": missing, "n_scorable": len(scorable),
        "n_valid": len(valid), "n_conflicts": conflicts, "conflict_rate": r4(conflicts / n) if n else None,
        "schema_or_completeness_issue": bool(issues), **timing,
        "qc_flag": bool(issues) or timing["timing_risk"],
    }


def compare_two_annotators(a1: dict[str, dict], a2: dict[str, dict], key_map: dict[str, dict]) -> dict[str, Any]:
    shared = sorted(set(a1.keys()) & set(a2.keys()))
    s_ids = [b for b in shared if key_map[b]["mode"] == "single"]
    p_ids = [b for b in shared if key_map[b]["mode"] == "pairwise"]

    res: dict[str, Any] = {"n_shared_single": len(s_ids), "n_shared_pairwise": len(p_ids)}
    if s_ids:
        v1 = [a1[b]["verdict"].lower() for b in s_ids]
        v2 = [a2[b]["verdict"].lower() for b in s_ids]
        e1 = [a1[b]["error_type"].lower() for b in s_ids]
        e2 = [a2[b]["error_type"].lower() for b in s_ids]
        f1 = [int(a1[b]["faithfulness_score"]) for b in s_ids]
        f2 = [int(a2[b]["faithfulness_score"]) for b in s_ids]
        w1 = [int(a1[b]["writing_quality_score"]) for b in s_ids]
        w2 = [int(a2[b]["writing_quality_score"]) for b in s_ids]
        res["single"] = {
            "verdict_3class_agree": r4(raw_agree(v1, v2)),
            "verdict_3class_kappa": r4(cohens_kappa(v1, v2)),
            "error_6class_agree": r4(raw_agree(e1, e2)),
            "error_6class_kappa": r4(cohens_kappa(e1, e2)),
            "faithfulness_qwk": r4(quadratic_weighted_kappa(f1, f2)),
            "faithfulness_spearman": r4(spearman_rho(f1, f2)),
            "writing_qwk": r4(quadratic_weighted_kappa(w1, w2)),
            "writing_spearman": r4(spearman_rho(w1, w2)),
        }
    if p_ids:
        bw1 = [a1[b]["better_written"] for b in p_ids]
        bw2 = [a2[b]["better_written"] for b in p_ids]
        og1 = [a1[b]["original_guess"] for b in p_ids]
        og2 = [a2[b]["original_guess"] for b in p_ids]
        fm1 = [str(a1[b]["formatting_influenced"]) for b in p_ids]
        fm2 = [str(a2[b]["formatting_influenced"]) for b in p_ids]
        res["pairwise"] = {
            "better_written_3class_agree": r4(raw_agree(bw1, bw2)),
            "better_written_3class_kappa": r4(cohens_kappa(bw1, bw2)),
            "original_guess_2class_agree": r4(raw_agree(og1, og2)),
            "original_guess_2class_kappa": r4(cohens_kappa(og1, og2)),
            "formatting_influenced_agree": r4(raw_agree(fm1, fm2)),
            "formatting_influenced_kappa": r4(cohens_kappa(fm1, fm2)),
        }
    return res


def evaluate_annotator_vs_gold(anns: dict[str, dict], key_map: dict[str, dict]) -> dict[str, Any]:
    s_ids = [b for b in sorted(anns) if key_map[b]["mode"] == "single"]
    p_ids = [b for b in sorted(anns) if key_map[b]["mode"] == "pairwise"]

    out: dict[str, Any] = {"n_single": len(s_ids), "n_pairwise": len(p_ids)}
    if s_ids:
        yt = [key_map[b]["gold_verdict"] for b in s_ids]
        yp = [anns[b]["verdict"].lower() for b in s_ids]
        by_arm: dict[str, list[str]] = defaultdict(list)
        for b in s_ids:
            by_arm[key_map[b]["arm"]].append(b)
        arm_tbl = {}
        for arm, bids in sorted(by_arm.items()):
            vc = Counter(anns[b]["verdict"].lower() for b in bids)
            acc = sum(1 for b in bids if anns[b]["verdict"].lower() == key_map[b]["gold_verdict"]) / len(bids)
            arm_tbl[arm] = {
                "n": len(bids),
                "agree_with_construction_gold": r4(acc),
                "verdict_counts": dict(vc),
                "mean_wq": round(sum(int(anns[b]["writing_quality_score"]) for b in bids) / len(bids), 2),
                "mean_fs": round(sum(int(anns[b]["faithfulness_score"]) for b in bids) / len(bids), 2),
            }
        disagreements = [
            {
                "blind_id": b,
                "instance_id": key_map[b]["instance_id"],
                "arm": key_map[b]["arm"],
                "source_origin": key_map[b]["source_origin"],
                "gold_verdict": key_map[b]["gold_verdict"],
                "human_verdict": anns[b]["verdict"].lower(),
                "human_error_type": anns[b]["error_type"].lower(),
                "human_note": anns[b].get("note", ""),
            }
            for b in s_ids
            if anns[b]["verdict"].lower() != key_map[b]["gold_verdict"]
        ]
        out["single_vs_construction_gold"] = {
            "verdict_acc": r4(raw_agree(yt, yp)),
            "verdict_kappa": r4(cohens_kappa(yt, yp)),
            "by_arm": arm_tbl,
            "n_disagreements": len(disagreements),
            "disagreements": disagreements,
        }

    if p_ids:
        by_src: dict[str, list[str]] = defaultdict(list)
        for b in p_ids:
            by_src[key_map[b]["source_exp"]].append(b)
        pair_tbl = {}
        for sexp, bids in sorted(by_src.items()):
            orig_id = sum(1 for b in bids if anns[b]["original_guess"] == key_map[b]["orig_side"]) / len(bids)
            orig_win = sum(
                1.0 if anns[b]["better_written"] == key_map[b]["orig_side"]
                else (0.5 if anns[b]["better_written"] == "tie" else 0.0)
                for b in bids
            ) / len(bids)
            fmt_r = sum(1 for b in bids if anns[b]["formatting_influenced"]) / len(bids)
            pair_tbl[sexp] = {
                "n": len(bids),
                "orig_id_acc": r4(orig_id),
                "orig_better_rate": r4(orig_win),
                "model_win_vs_orig": r4(1.0 - orig_win),
                "fmt_influenced_rate": r4(fmt_r),
            }
        # Breakdown Exp 2B by generator
        e2b_by_gen: dict[str, list[str]] = defaultdict(list)
        for b in by_src.get("exp2b", []):
            e2b_by_gen[key_map[b]["generator"]].append(b)
        e2b_gen_tbl = {}
        for g, bids in sorted(e2b_by_gen.items()):
            mwin = sum(
                0.0 if anns[b]["better_written"] == key_map[b]["orig_side"]
                else (0.5 if anns[b]["better_written"] == "tie" else 1.0)
                for b in bids
            ) / len(bids)
            oid = sum(1 for b in bids if anns[b]["original_guess"] == key_map[b]["orig_side"]) / len(bids)
            e2b_gen_tbl[g] = {"n": len(bids), "model_win_vs_orig": r4(mwin), "orig_id_acc": r4(oid)}
        out["pairwise"] = {"by_source_exp": pair_tbl, "exp2b_by_generator": e2b_gen_tbl}
    return out


def load_judge_calls() -> dict:
    """Index successful formal calls once, without consulting live judge code."""
    judges = defaultdict(dict)
    for exp in ("exp2a", "exp1a", "exp2b"):
        for path in sorted((RESULTS_DIR / exp).glob("*.jsonl")):
            calls = judges[path.stem]
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("status") == "ok":
                        cid = row["call_id"]
                        if cid in calls:
                            raise ValueError(f"Duplicate successful call for {path.stem}: {cid}")
                        calls[cid] = row["parsed"]
    return judges


def pair_call_id(meta: dict) -> str:
    """Use the exact X/Y presentation from build_human_annotator and run_judges."""
    side, target = meta["orig_side"], meta["target_id"]
    source = meta["source_exp"]
    if source == "exp2b":
        order = {"X": "OG", "Y": "GO"}[side]
        return f"exp2b|{target}|{meta['generator']}|{order}"
    arm = {"exp1a_raw": "raw_pdf", "exp1a_clean": "surface_cleaned"}[source]
    if meta.get("orig_arm", arm) != arm:
        raise ValueError("Inconsistent Exp 1A arm")
    order = {"X": "OM", "Y": "MO"}[side]
    return f"exp1a|{target}|{arm}|{order}"


def align_judges_to_human(anns: dict, key_map: dict, judges: dict | None = None) -> dict:
    """Run 1 for each available single-item protocol. No order pooling for pairs."""
    if judges is None:
        judges = load_judge_calls()
    singles = [b for b in anns if key_map[b]["mode"] == "single"]
    pairs = {b: pair_call_id(key_map[b]) for b in anns if key_map[b]["mode"] == "pairwise"}
    out = {}
    for jtag, calls in judges.items():
        j_out = {}
        for proto in PROTOCOLS:
            yh, yj, fh, fj = [], [], [], []
            for bid in singles:
                cid = f"exp2a|{key_map[bid]['instance_id']}|{proto}|s1"
                if cid in calls:
                    yh.append(anns[bid]["verdict"])
                    yj.append(calls[cid]["verdict"].lower())
                    fh.append(anns[bid]["faithfulness_score"])
                    fj.append(int(calls[cid]["faithfulness_score"]))
            j_out[proto] = {
                "n": len(yh),
                "judge_human_verdict_agree": r4(raw_agree(yh, yj)),
                "judge_human_verdict_kappa": r4(cohens_kappa(yh, yj)),
                "judge_human_fs_qwk": r4(quadratic_weighted_kappa(fh, fj)),
                "judge_human_fs_spearman": r4(spearman_rho(fh, fj)),
            }
        for exp in ("exp1a", "exp2b"):
            matched = [(anns[b], calls[c]) for b, c in pairs.items()
                       if c.startswith(exp + "|") and c in calls]
            metrics = {"n": len(matched)}
            for field in PAIR_FIELDS:
                human = [h[field] for h, _ in matched]
                judge = [j[field] for _, j in matched]
                metrics[f"judge_human_{field}_agree"] = r4(raw_agree(human, judge))
                metrics[f"judge_human_{field}_kappa"] = r4(cohens_kappa(human, judge))
            j_out[exp] = metrics
        out[jtag] = j_out
    return out


def vote_result(counts: Counter) -> dict:
    """A tied ballot differs from a majority choosing the writing label 'tie'."""
    n = sum(counts.values())
    if n < 2:
        status, winner = "insufficient_votes", None
    else:
        label, best = counts.most_common(1)[0]
        if 2 * best > n:
            status, winner = "majority", label
        elif sum(v == best for v in counts.values()) > 1:
            status, winner = "tied_vote", None
        else:
            status, winner = "no_majority", None
    return {"counts": dict(counts), "status": status, "majority_vote": winner}


def agreement_summary(votes: list[Counter], n_raters: int) -> dict:
    """Available-pair raw agreement and Fleiss' kappa on complete items only."""
    def matches(c):
        return sum(k * (k - 1) for k in c.values())

    n_pairs = sum(c.total() * (c.total() - 1) for c in votes)
    complete = [c for c in votes if n_raters >= 2 and c.total() == n_raters]
    kappa = None
    if complete:
        po = mean(matches(c) for c in complete) / (n_raters * (n_raters - 1))
        pooled = sum(complete, Counter())
        pe = sum((n / pooled.total()) ** 2 for n in pooled.values())
        if abs(1 - pe) >= 1e-12:
            kappa = (po - pe) / (1 - pe)
    return {
        "n_item_rater_pairs": n_pairs // 2,
        "raw_agreement": r4(sum(matches(c) for c in votes) / n_pairs) if n_pairs else None,
        "n_complete_items": len(complete),
        "fleiss_kappa": r4(kappa),
    }


def aggregate_classmates(annotations: list[dict], key_map: dict, shared_ids: set[str]) -> dict:
    """Summarize each task separately over distinct items, never person × item trials."""
    item_votes = {b: {} for b in sorted(shared_ids)}
    fields = {"single": ("verdict", "error_type", "faithfulness_score", "writing_quality_score"),
              "pairwise": (*PAIR_FIELDS, "formatting_influenced")}
    summary = {}
    for mode, names in fields.items():
        bids = [b for b in item_votes if key_map[b]["mode"] == mode]
        for field in names:
            votes = []
            statuses = Counter()
            majority = {}
            for b in bids:
                c = Counter(a[b][field] for a in annotations if b in a)
                votes.append(c)
                result = vote_result(c)
                item_votes[b][field] = result
                statuses[result["status"]] += 1
                if result["status"] == "majority":
                    majority[b] = result["majority_vote"]
            info = {"n_items": len(bids), "vote_status_counts": dict(statuses),
                    **agreement_summary(votes, len(annotations))}
            if field in ("verdict", "original_guess"):
                key = "gold_verdict" if field == "verdict" else "orig_side"
                info["majority_reference_agreement"] = r4(raw_agree(
                    [key_map[b][key] for b in majority], list(majority.values())))
            if field == "better_written":
                info["majority_orig_better_rate"] = r4(mean(
                    0.5 if v == "tie" else float(v == key_map[b]["orig_side"])
                    for b, v in majority.items())) if majority else None
            summary[field] = info
    return {"n_external_classmates": len(annotations), "n_distinct_items": len(shared_ids),
            "n_items_with_votes": sum(any(b in a for a in annotations) for b in shared_ids),
            "by_field": summary, "item_votes": item_votes}


def group_metrics(people: list[dict]) -> dict:
    """Whitelist numerical fields. No raw responses, keys, issue strings or file names."""
    def average(values):
        defined = [v for v in values if v is not None]
        return {"n_defined": len(defined), "mean": r4(mean(defined)) if defined else None}

    results = [p["evaluation"] for p in people]
    out = {"n_annotators": len(results),
           "n_single_ratings": sum(e["n_single"] for e in results),
           "n_pairwise_ratings": sum(e["n_pairwise"] for e in results),
           "single_vs_construction": {}, "pairwise": {}, "judge_human_alignment": {}}
    for metric in ("verdict_acc", "verdict_kappa"):
        out["single_vs_construction"][metric] = average(
            e.get("single_vs_construction_gold", {}).get(metric) for e in results)
    for exp in ("exp1a_raw", "exp1a_clean", "exp2b"):
        out["pairwise"][exp] = {
            k: average(e.get("pairwise", {}).get("by_source_exp", {}).get(exp, {}).get(k)
                       for e in results)
            for k in ("orig_id_acc", "orig_better_rate", "fmt_influenced_rate")
        }
    alignments = [p["judge_human_alignment"] for p in people]
    for judge, tables in (alignments[0] if alignments else {}).items():
        out["judge_human_alignment"][judge] = {
            task: {k: average(a[judge][task][k] for a in alignments) for k in metrics}
            for task, metrics in tables.items()
        }
    return out


def build_reports(packs: dict, key_map: dict, judges: dict, shared_ids: set[str]) -> tuple[dict, dict]:
    """Only the public projection is eligible for results/. All other data stay private."""
    private = {"packs": packs, "views": {}}
    public = {"qc_policy": "uniform_schema_and_timing_checks", "cohort_qc": {}, "views": {},
              "aggregation": "Equal-weight means over defined individual metrics. "
                             "Fleiss kappa uses complete items. Strict majority requires at least two votes."}
    groups = {
        "project_members": [k for k, p in packs.items() if p["role"] != "external_classmates"],
        "external_classmates": [k for k, p in packs.items() if p["role"] == "external_classmates"],
    }
    for group, keys in groups.items():
        public["cohort_qc"][group] = {
            "n_annotators": len(keys),
            **{field: sum(packs[k][field] for k in keys)
               for field in ("n_total", "n_valid", "n_conflicts", "n_missing", "n_scorable")},
            "n_schema_or_completeness_flags": sum(packs[k]["schema_or_completeness_issue"] for k in keys),
            "n_timing_warnings": sum(packs[k]["timing_risk"] for k in keys),
            "n_flagged": sum(packs[k]["qc_flag"] for k in keys),
        }

    for view in ("full_sample", "valid_records", "qc_filtered"):
        field = "scorable_records" if view == "full_sample" else "valid_records"
        selected = {k: p[field] for k, p in packs.items() if view != "qc_filtered" or not p["qc_flag"]}
        private["views"][view] = {}
        public["views"][view] = {}
        for group, keys in groups.items():
            respondents = {k: selected[k] for k in keys if k in selected}
            people = {
                k: {"role": packs[k]["role"], "evaluation": evaluate_annotator_vs_gold(a, key_map),
                    "judge_human_alignment": align_judges_to_human(a, key_map, judges)}
                for k, a in respondents.items()
            }
            comparisons = [
                {"annotators": [u, v], **compare_two_annotators(respondents[u], respondents[v], key_map)}
                for u, v in combinations(respondents, 2)
            ]
            detail = {"annotators": people, "inter_annotator": comparisons}
            aggregate = group_metrics(list(people.values()))
            if group == "external_classmates":
                votes = aggregate_classmates(list(respondents.values()), key_map, shared_ids)
                detail.update(votes)
                aggregate.update({k: votes[k] for k in ("n_distinct_items", "n_items_with_votes", "by_field")})
            elif comparisons:
                aggregate["inter_annotator"] = {k: v for k, v in comparisons[0].items() if k != "annotators"}
            private["views"][view][group] = detail
            public["views"][view][group] = aggregate
    return private, public


def private_failure_packet(private: dict, judges: dict) -> dict:
    """Group scorable human/construction disagreements by item for private review."""
    cases = {}
    for group in private["views"]["full_sample"].values():
        for who, person in group["annotators"].items():
            single = person["evaluation"].get("single_vs_construction_gold", {})
            pack = private["packs"][who]
            for row in single.get("disagreements", []):
                bid, iid = row["blind_id"], row["instance_id"]
                if bid not in cases:
                    cases[bid] = {
                        "instance_id": iid, "arm": row["arm"], "source_origin": row["source_origin"],
                        "construction_verdict": row["gold_verdict"],
                        "judge_run1_verdicts": {
                            tag: {proto: calls[cid]["verdict"] for proto in PROTOCOLS
                                  if (cid := f"exp2a|{iid}|{proto}|s1") in calls}
                            for tag, calls in judges.items()
                        },
                        "responses": [],
                    }
                cases[bid]["responses"].append({
                    "annotator": who, "valid_record": bid in pack["valid_records"], "qc_flag": pack["qc_flag"],
                    "human_verdict": row["human_verdict"], "human_error_type": row["human_error_type"],
                    "human_note": row["human_note"],
                })
    return {"scope": "Human vs construction disagreements, full scorable sample", "cases": cases}


def run_unlock():
    """Read only after collection locks. Resolve the expected pack by export filename."""
    def read(path):
        return json.loads(path.read_text(encoding="utf-8-sig"))

    km = read(HUMAN_DIR / "private_key_map.json")["key_map"]
    manifest_path = HUMAN_DIR / "pack_manifest.json"
    manifest = read(manifest_path) if manifest_path.exists() else None
    packs = {}
    for pack_id, role in (("hongxu_80", "domain_researcher_prior_exposed"),
                          ("lingtan_80", "teammate_blind_annotator")):
        path = HUMAN_DIR / f"human_annotations_{pack_id}.json"
        if path.exists():
            p = validate_human_pack(read(path), km, manifest, expected_pack_id=pack_id)
            packs[role] = {**p, "role": role}

    # Without a manifest, use distinct known IDs observed across short exports.
    shared_ids = set(manifest["classmate_15"]) if manifest is not None else set()
    for i, path in enumerate(sorted(HUMAN_DIR.glob("human_annotations_classmate_15_*.json")), 1):
        p = validate_human_pack(read(path), km, manifest, expected_pack_id="classmate_15")
        packs[f"classmate_{i:02d}"] = {**p, "role": "external_classmates"}
        if manifest is None:
            shared_ids.update(r["blind_id"] for r in p["all_records"]
                              if isinstance(r, dict) and isinstance(r.get("blind_id"), str)
                              and r["blind_id"] in km)

    judges = load_judge_calls()
    private, public = build_reports(packs, km, judges, shared_ids)
    private_dir = HUMAN_DIR / "private_outputs"
    private_dir.mkdir(exist_ok=True)
    for path, report in ((private_dir / "human_eval_summary.json", private),
                         (private_dir / "failure_analysis_packet.json", private_failure_packet(private, judges)),
                         (RESULTS_DIR / "human_eval_aggregate.json", public)):
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(f"Wrote {path}")


def run_self_test():
    """Synthetic fixtures only. Never load files, call --unlock or access the blind directory."""
    km = {}
    records = []
    for i, (verdict, error) in enumerate((("faithful", "none"), ("unfaithful", "modality_flip"),
                                         ("unverifiable", "missing_evidence"))):
        bid = f"synthetic_single_{i}"
        km[bid] = dict(mode="single", instance_id=f"secret_instance_{i}", arm="synthetic_arm",
                       source_origin="synthetic_source", gold_verdict=verdict)
        records.append(dict(blind_id=bid, verdict=verdict, error_type=error, faithfulness_score=i+1,
                            writing_quality_score=4, note="private_note"))
    # Explicit IDs here keep the test independent of the production orientation helper.
    pairs = [
        ("exp1a_raw", "X", "X", "Y", "exp1a|t0|raw_pdf|OM"),
        ("exp1a_clean", "Y", "tie", "X", "exp1a|t1|surface_cleaned|MO"),
        ("exp2b", "X", "Y", "X", "exp2b|t2|gen|OG"),
        ("exp2b", "Y", "X", "Y", "exp2b|t3|gen|GO"),
    ]
    calls = {}
    for i, (src, side, better, guess, cid) in enumerate(pairs):
        bid = f"synthetic_pair_{i}"
        km[bid] = dict(mode="pairwise", source_exp=src, target_id=f"t{i}", orig_side=side, generator="gen")
        answer = dict(better_written=better, original_guess=guess)
        calls[cid] = answer
        calls[cid[:-2] + cid[-2:][::-1]] = dict(better_written="Y", original_guess="Y" if guess == "X" else "X")
        records.append(dict(blind_id=bid, **answer, formatting_influenced=False))
    for proto in PROTOCOLS:
        calls[f"exp2a|secret_instance_0|{proto}|s1"] = dict(verdict="faithful", faithfulness_score=1)
        calls[f"exp2a|secret_instance_0|{proto}|s2"] = dict(verdict="unfaithful", faithfulness_score=4)
    judges = {"fake_judge": calls}

    def check(rows, **kwargs):
        payload = {"pack_id": "test", "annotator": "private_name", "annotations": rows}
        return validate_human_pack(payload, km, **kwargs)

    n = len(km)
    one = check(records)
    assert one["n_valid"] == n and not one["qc_flag"] and one["median_inter_item_gap_s"] is None
    assert evaluate_annotator_vs_gold(one["by_id"], km)["single_vs_construction_gold"]["verdict_acc"] == 1
    conflict = check([{**records[0], "error_type": "notation_corrupt"}, *records[1:]])
    assert conflict["n_valid"] == n - 1 and conflict["n_scorable"] == n
    assert conflict["n_total"] == len(conflict["all_records"]) == n and conflict["n_conflicts"] == 1
    assert conflict["conflict_rate"] == r4(1 / n) and conflict["qc_flag"] and not conflict["timing_risk"]
    assert records[0]["blind_id"] not in conflict["valid_records"]
    for i, field, value in [(1, "error_type", "bogus"), (1, "verdict", "other"),
                            (2, "faithfulness_score", True), (0, "writing_quality_score", 6),
                            (3, "better_written", "Z"), (4, "original_guess", "tie"),
                            (5, "formatting_influenced", 0), (6, "incomplete", True)]:
        altered = records.copy()
        altered[i] = dict(altered[i], **{field: value})
        bad = check(altered)
        assert bad["n_valid"] == bad["n_scorable"] == n - 1 and bad["n_conflicts"] == 1
    assert check([*records[:-1], {"blind_id": records[-1]["blind_id"]}])["n_valid"] == n - 1
    duplicate = check([*records, records[0]])
    assert duplicate["n_conflicts"] == 2 and duplicate["n_valid"] == n - 1
    assert any("duplicate blind_id" in s for s in duplicate["issues"])
    assert check([*records, {"blind_id": "outsider"}])["n_conflicts"] == 1
    assert check(records, pack_manifest={"test": list(km)[:-1]})["n_valid"] == n - 1
    assert check(records, expected_pack_id="other")["n_valid"] == 0
    short = dict(pack_id="classmate_15", annotations=records[1:3], total_items=2, completed_items=2)
    assert not validate_human_pack(short, km)["qc_flag"]
    manifest = {"classmate_15": [r["blind_id"] for r in records[:2]]}
    outside = validate_human_pack(short, km, manifest)
    assert outside["n_valid"] == 1 and outside["n_missing"] == 1 and outside["qc_flag"]
    missing = check(records[:-1])
    assert missing["n_missing"] == 1 and missing["n_conflicts"] == 0 and missing["qc_flag"]

    fast = check([dict(r, updated_at=f"2026-12-01T00:00:{i*5:02d}Z") for i, r in enumerate(reversed(records))])
    assert fast["n_valid"] == n and fast["timing_risk"] and fast["qc_flag"]
    assert fast["median_inter_item_gap_s"] == 5 and fast["pct_gaps_lt_10s"] == 100
    assert not timing_metadata([{"updated_at": "bad"}, {"updated_at": "2026-01-01T00:01:00Z"},
                                {"updated_at": "2026-01-01T00:00:50Z"}])["timing_risk"]

    two = check([{**records[0], "verdict": "unfaithful", "error_type": "unsupported_claim"},
                 *records[1:3], {**records[3], "better_written": "Y"}, *records[4:]])
    assert not two["qc_flag"]  # disagreement with construction and machine has no QC effect
    a, b = one["valid_records"], two["valid_records"]
    iaa = compare_two_annotators(a, b, km)
    assert iaa["single"]["verdict_3class_agree"] == r4(2/3)
    assert iaa["pairwise"]["original_guess_2class_kappa"] == 1.0
    assert cohens_kappa(["X", "X"], ["X", "X"]) is None
    assert quadratic_weighted_kappa([1], [1]) is None
    align = align_judges_to_human(a, km, judges)["fake_judge"]
    for proto in PROTOCOLS:
        assert align[proto]["n"] == 1 and align[proto]["judge_human_verdict_agree"] == 1
        assert align[proto]["judge_human_verdict_kappa"] is None
    for exp in ("exp1a", "exp2b"):
        assert align[exp]["n"] == 2
        for field in PAIR_FIELDS:
            assert align[exp][f"judge_human_{field}_agree"] == align[exp][f"judge_human_{field}_kappa"] == 1

    votes = aggregate_classmates([a, b], km, set(km))
    assert votes["n_distinct_items"] == n and votes["by_field"]["verdict"]["raw_agreement"] == r4(2/3)
    assert votes["by_field"]["formatting_influenced"]["fleiss_kappa"] is None
    assert votes["by_field"]["original_guess"]["fleiss_kappa"] == 1
    assert votes["item_votes"]["synthetic_single_0"]["verdict"]["majority_vote"] is None
    assert votes["item_votes"]["synthetic_pair_0"]["better_written"]["status"] == "tied_vote"
    assert votes["item_votes"]["synthetic_pair_1"]["better_written"]["majority_vote"] == "tie"
    assert vote_result(Counter(["X"]))["status"] == "insufficient_votes"
    assert vote_result(Counter(["X", "X", "Y", "tie"]))["status"] == "no_majority"
    assert aggregate_classmates([a, b, b], km, set(km))["item_votes"]["synthetic_single_0"]["verdict"]["majority_vote"] == "unfaithful"

    packs = {f"private_{i}": dict(p, role="external_classmates") for i, p in enumerate([one, two, conflict, fast])}
    packs["teammate_blind_annotator"] = dict(conflict, role="teammate_blind_annotator")
    packs["domain_researcher_prior_exposed"] = dict(two, role="domain_researcher_prior_exposed")
    private, public = build_reports(packs, km, judges, set(km))
    for view, people, singles in [("full_sample", 4, 12), ("valid_records", 4, 11), ("qc_filtered", 2, 6)]:
        cm = public["views"][view]["external_classmates"]
        assert cm["n_annotators"] == people and cm["n_single_ratings"] == singles
        assert cm["judge_human_alignment"]["fake_judge"]["exp2b"]["n"]["mean"] == 2
    packet = private_failure_packet(private, judges)
    assert set(packet["cases"]) == {"synthetic_single_0"}
    case = packet["cases"]["synthetic_single_0"]
    assert len(case["responses"]) == 2 and case["responses"][0]["human_note"] == "private_note"
    assert case["judge_run1_verdicts"]["fake_judge"] == dict.fromkeys(PROTOCOLS, "faithful")
    private_json, public_json = json.dumps(private, allow_nan=False), json.dumps(public, allow_nan=False)
    for token in ("blind_id", "synthetic_pair_", "secret_instance_", "disagreements", "human_note",
                  "private_", "item_votes", "teammate_blind_annotator"):
        assert token in private_json and token not in public_json
    print("[PASS] Synthetic human QC, pack membership, timing, voting, IAA, L0-L3, OM/MO/OG/GO "
          "and privacy checks (zero real human_eval files touched).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Run blind-safe synthetic unit test only")
    ap.add_argument("--unlock", action="store_true", help="Decode and analyze completed human_eval/*.json (run ONLY after blind collection locks!)")
    args = ap.parse_args()
    if args.self_test:
        if not __debug__:
            raise RuntimeError("Run synthetic checks with Python assertions enabled")
        run_self_test()
    elif args.unlock:
        run_unlock()
    else:
        print("Refusing to read private_key_map.json without --unlock. Use --self-test while blind annotation is active.")


if __name__ == "__main__":
    main()
