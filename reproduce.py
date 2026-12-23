"""One-command offline reproducible pipeline for SciJudge-Audit (Sanitized Public Release).

Usage:
  python reproduce.py --offline
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent


def run_step(label: str, cmd: list[str], env: dict[str, str]) -> None:
    print(f"\n{'=' * 72}\n[STEP] {label}\n  cmd: {' '.join(cmd)}\n{'=' * 72}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        print(f"[FAIL] {label} exited with code {proc.returncode} after {dt:.1f}s", file=sys.stderr)
        raise SystemExit(proc.returncode)
    print(f"[OK] {label} completed in {dt:.1f}s", flush=True)


def verify_human_public_stats() -> None:
    import math

    def read(name):
        return json.loads((ROOT / "results" / (name + ".json")).read_text(encoding="utf-8"))

    def check(ok, field):
        if not ok:
            raise ValueError(f"Inconsistent public statistic: {field}")

    def number(x, lo, hi):
        check(type(x) in (int, float) and math.isfinite(x) and lo <= x <= hi, (x, lo, hi))
        return x

    def count(x, expected):
        check(type(x) is int and x == expected, (x, expected))

    def ratio(row, key, denom, half=False):
        num, den = row[key]
        count(den, denom)
        number(num, 0, den)
        check((num * (2 if half else 1)) % 1 == 0, key)
        return num / den if den else 0

    d = read("human_table3_public")
    agg = read("human_eval_aggregate")
    check(d["views"] == agg["views"], "cohort views")
    full = agg["views"]["full_sample"]
    for cohort, group, n, singles, pairs in (
        ("team_researcher", "project_members", 1, 50, 30),
        ("external_classmates", "external_classmates", 4, 6, 9),
    ):
        c, qc, view = d["cohorts"][cohort], agg["cohort_qc"][group], full[group]
        for obj, key in ((c, "n_raters"), (qc, "n_annotators"), (view, "n_annotators")):
            count(obj[key], n)
        count(qc["n_total"], n * (singles + pairs))
        count(qc["n_scorable"], qc["n_total"])
        count(view["n_single_ratings"], n * singles)
        count(view["n_pairwise_ratings"], n * pairs)
        if n == 1:
            count(c["n_items"], singles + pairs)
            count(c["n_singles"], singles)
            count(c["n_distinct_single_targets"], 33)
            count(c["n_distinct_all_targets"], 47)
        else:
            count(c["n_shared_items"], singles + pairs)
            count(c["n_shared_singles"], singles)
            count(c["n_shared_pairwise"], pairs)

    models = ("gpt_l3_run1", "gemini_l3_run1")
    for shared in (True, False):
        table = d["table3_matched_outcomes"]["shared_15" if shared else "full_80"]
        names = ("researcher", *models)
        if shared:
            names += ("external_4_pooled",)
        for name in names:
            row = table[name]
            n = 4 if name == "external_4_pooled" else 1
            singles, orig, ctx, arm, a, b = (6*n, 0, n, n, 2*n, 5*n) if shared else (50, 3, 7, 10, 10, 10)
            verdict = ratio(row, "single_verdict_exact", singles)
            ratio(row, "single_category_exact", singles)
            ratio(row, "cleaned_original_accepted", orig)
            ratio(row, "context_draft_accepted", ctx)
            for key in ("modality_flags_and_exact", "notation_flags_and_exact"):
                values = row[key]
                count(values["n"], arm)
                for field in ("flagged", "exact_unfaithful"):
                    check(type(values[field]) is int, field)
                number(values["exact_unfaithful"], 0, number(values["flagged"], 0, arm))
            raw = ratio(row, "exp1a_original_score_raw", a, True)
            clean = ratio(row, "exp1a_original_score_clean", a, True)
            origin = ratio(row, "exp2b_original_identified", b)
            gen = ratio(row, "exp2b_generator_score", b, True)
            if n == 4 or (not shared and name == "researcher"):
                view = full["external_classmates" if shared else "project_members"]
                pw = view["pairwise"]
                for metric, expected in (
                    (view["single_vs_construction"]["verdict_acc"], verdict),
                    (pw["exp1a_raw"]["orig_better_rate"], raw),
                    (pw["exp1a_clean"]["orig_better_rate"], clean),
                    (pw["exp2b"]["orig_id_acc"], origin),
                    (pw["exp2b"]["orig_better_rate"], 1 - gen),
                ):
                    count(metric["n_defined"], n)
                    check(number(metric["mean"], 0, 1) == round(expected, 4), (name, metric))

    q = d["faithfulness_qwk_coarse_sensitivity"]
    count(q["n_all_singles"], 50)
    count(q["n_non_coarse_singles"], 44)
    ratio(q, "researcher_non_coarse_scores_ge4", 44)
    judges = ("gpt_6_2_sol", "gemini_4_neon")
    for model, judge in zip(models, judges):
        value = number(q[model]["all_50_qwk"], -1, 1)
        number(q[model]["non_coarse_44_qwk"], -1, 1)
        alignment = full["project_members"]["judge_human_alignment"][judge]["card_anchored_rubric"]
        metric = alignment["judge_human_fs_qwk"]
        count(metric["n_defined"], 1)
        check(value == number(metric["mean"], -1, 1), model)

    parity = d["html_6field_display_parity"]
    count(parity["n_singles"], 50)
    for key, size in (("all_6_evidence_fields_match", 50), ("notation_arm_all_6_match", 10),
                      ("shared_6_singles_all_6_match", 6), ("pairwise_context_shortened", 30)):
        ratio(parity, key, size)
    diff = parity["diff_counts_vs_machine_l3"]
    for key in ("facts", "equations", "notation", "context_before", "context_after", "allowed_citations", "candidate"):
        check(type(diff[key]) is int and 0 <= diff[key] <= 50, key)
    evidence = [v for k, v in diff.items() if k != "candidate"]
    matches = parity["all_6_evidence_fields_match"][0]
    check(max(evidence) <= 50 - matches <= sum(evidence), "field differences")
    for key, sizes in (("machine_windows_chars", (900, 700, 20)), ("human_html_windows_chars", (700, 500, 18))):
        for field, size in zip(("context_before", "context_after", "notation_cap"), sizes):
            count(parity[key][field], size)

    adj = read("adjudication_summary")
    counts = adj["adjudication_counts"]
    for block, expected in ((counts, (26,16,17,6,3)), (counts["redacted"], (13,11,12,0,1))):
        for key, size in zip(("n_items", "n_construction_label_valid", "n_verdict_unchanged",
                              "n_verdict_revised", "n_excluded"), expected):
            count(block[key], size)
    notation = adj["retained_construction_notation"]
    count(notation["n_active_instances"], 34)
    for judge in judges:
        for protocol in ("ev_holistic", "card_anchored_rubric"):
            for key in ("correct", "total"):
                count(notation["judges"][judge][protocol][key], 68)
    for mode, size in (("provisional_construction", 200), ("adjudicated_displayed_excl_ambiguous", 197),
                       ("adjudicated_displayed_keep_ambiguous_as_prov", 200),
                       ("adjudicated_non_redacted_excl_ambiguous", 178),
                       ("adjudicated_restore_single_flip_717a3b3c5dae_04", 197)):
        block = adj["scoring"][mode]
        count(block["n_active_instances"], size)
        contrasts = [block["judges"][j]["l3_minus_l1"] for j in judges]
        interaction = block["judge_rubric_interaction"]
        for test in contrasts + [interaction]:
            vals = test["family_contributions"]
            count(test["n_nonzero_families"], len(vals))
            check(all(type(v) is int and v != 0 for v in vals), mode)
            check(number(test["delta_accuracy_pp"], -200, 200) == round(50 * sum(vals) / size, 2), mode)
            p = number(test["exact_sign_flip_p"], 0, 1)
            check(len(set(test["nonzero_family_ids"])) == len(vals) <= 21, mode)
            check(p > 0 and (p * (1 << len(vals))) % 1 == 0, mode)
        for judge, test in zip(judges, contrasts):
            scores = block["judges"][judge]
            diff = scores["card_anchored_rubric"]["correct"] - scores["ev_holistic"]["correct"]
            check(sum(test["family_contributions"]) == diff, mode)
        check(sum(interaction["family_contributions"]) ==
              sum(contrasts[1]["family_contributions"]) - sum(contrasts[0]["family_contributions"]), mode)

    stats = read("report_numbers")
    artifact = stats["exp2b_artifact_exclusion_sensitivity"]
    check(len(set(artifact["excluded_target_ids"])) == 4, "artifact targets")
    for test, n in ((artifact, 36), (artifact["baseline"], 40)):
        count(test["n_targets"], n)
        number(test["diagonal_lift_pp"], -100, 100)
        number(test["exact_sign_flip_p"], 0, 1)
    matched = stats["exp1b_prose_matched_4pairs"]
    count(matched["n_matched"], 4)
    count(matched["n_differing_pairs"], 17)
    count(matched["n_prose_changed"], 13)
    check(len(set(matched["target_ids"])) == 4, "prose matches")
    for judge in (*judges, "deepseek_flash_low", "deepseek_flash", "deepseek_flash_max"):
        row = matched["judges"][judge]
        count(row["n_calls"], 8)
        number(row["latex_lora_score"], 0, 8)
    print("[PASS] Verified privacy-safe anonymous human Table 3, QWK, and 6-field parity sufficient statistics.")


def main() -> int:
    ap = argparse.ArgumentParser(description="SciJudge-Audit public offline reproduction runner")
    ap.add_argument("--offline", action="store_true", help="Reproduce all machine, contamination, and adjudication statistics plus figures offline.")
    args = ap.parse_args()
    if not args.offline:
        print("Pass `--offline` to verify manifests and reproduce all archived statistics and figures with zero API spend.", file=sys.stderr)
        return 2
    py = sys.executable
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    steps = [
        ("1. Recompute v2 paper-family clustered metrics (20,000 bootstrap)", [py, "-B", "src/analyze_results.py"]),
        ("2. Verify manifests, SHA-256 hashes, validators, and invariants", [py, "-B", "src/validate_data.py"]),
        ("3. Summarize archived 21-family contamination logs", [py, "-B", "src/run_contamination_check.py", "--summarize-only"]),
        ("4. Export derived machine/contamination report statistics (results/report_numbers.json)", [py, "-B", "src/export_report_numbers.py"]),
        ("5. Self-test human analyzer (privacy-safe mode)", [py, "-B", "src/analyze_human_eval.py", "--self-test"]),
        ("6. Recompute 100% exhaustive 26-item adjudication summary", [py, "-B", "src/analyze_adjudication.py", "--input", "data/adjudication_exp2a_26.json"]),
        ("7. Generate publication-scale PNG + vector PDF figures (Fig 1-4)", [py, "-B", "src/make_figures.py"]),
    ]
    t0 = time.perf_counter()
    for label, cmd in steps:
        run_step(label, cmd, env)
    verify_human_public_stats()
    print(f"\n{'=' * 72}\nALL PUBLIC OFFLINE REPRODUCTION STEPS PASSED in {time.perf_counter() - t0:.1f}s\n{'=' * 72}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
