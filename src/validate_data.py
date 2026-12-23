"""Data, manifest, validator, and synthetic regression test suite for SciJudge-Audit.

Runs 100% offline with zero API calls and zero access to private human answers.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import analyze_results as ar
import run_judges as rj

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


FROZEN_FILES = {
    "dev_pool_105.jsonl", "exp1a_base_50.jsonl", "exp1b_pairs_50.jsonl",
    "exp2a_base_50.jsonl", "exp2b_base_40.jsonl",
}
RELEASE_FILES = {f"data/{name}" for name in FROZEN_FILES} | {
    "DESIGN_CHARTER.md", "PROTOCOL_ACTUAL.md", "data/source_manifest.csv",
    "data/exp1a_pairs_50.jsonl", "data/exp2a_instances_200.jsonl", "data/exp2b_candidates_40.jsonl",
    "src/judge_prompts.py", "src/run_judges.py", "src/llm_clients.py",
    "src/analyze_results.py", "src/make_figures.py", "src/export_report_numbers.py",
    "src/analyze_adjudication.py",
    "data/adjudication_exp2a_26.json", "data/adjudication_exp2a_26_manifest.json",
}
PRIMARY = {"gpt_6_2_sol", "gemini_4_neon"}
JUDGES = PRIMARY | {"deepseek_flash", "deepseek_flash_low", "deepseek_flash_max"}
EXPERIMENTS = ("exp1a", "exp1b", "exp2a", "exp2b")


def verify_group(base: pathlib.Path, files: dict, expected: set[str], label: str):
    # A shortened manifest must fail even if every remaining hash matches.
    if set(files) != expected:
        raise ValueError(f"{label} membership mismatch: {sorted(set(files) ^ expected)}")
    for name, info in files.items():
        path = base / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError(f"SHA-256 mismatch on {name}")
        if "bytes" in info and path.stat().st_size != info["bytes"]:
            raise ValueError(f"Byte count mismatch on {name}")


def test_manifests():
    fm = json.loads((DATA_DIR / "freeze_manifest.json").read_text(encoding="utf-8"))
    rm = json.loads((DATA_DIR / "release_manifest.json").read_text(encoding="utf-8"))
    formal = {f"results/{exp}/{tag}.jsonl" for exp in EXPERIMENTS for tag in JUDGES}
    probes = {f"results/contamination/{tag}.jsonl"
              for tag in PRIMARY | {"deepseek_flash", "probe_items_42"}}
    verify_group(DATA_DIR, fm["files"], FROZEN_FILES, "freeze")
    verify_group(ROOT, rm["files"], RELEASE_FILES, "release")
    verify_group(ROOT, rm["support_files"], set(['results/human_table3_public.json', 'results/human_eval_aggregate.json', 'reproduce.py', 'src/validate_data.py', 'requirements.txt']), "support")
    verify_group(ROOT, rm["formal_result_logs"], formal, "formal logs")
    verify_group(ROOT, rm["contamination_logs"], probes, "contamination")
    print(f"[PASS] SHA-256 verified: {len(FROZEN_FILES)} frozen files, {len(RELEASE_FILES)} release files, 20 formal logs, 4 contamination archives")


def test_formal_coverage():
    total = 0
    for exp in EXPERIMENTS:
        expected = {job["call_id"]: job["meta"] for job in rj.build_jobs(exp)}
        for judge in sorted(JUDGES):
            path = RESULTS_DIR / exp / f"{judge}.jsonl"
            records, bad = ar.load_jsonl_strict(path)
            assert bad == 0, path
            seen = set()
            for row in records:
                if row["status"] != "ok":
                    continue  # Retain historical failed attempts in the ledger.
                cid = row["call_id"]
                assert row["judge"] == judge and cid not in seen, (path, cid)
                assert row["meta"] == expected[cid], (path, cid)
                seen.add(cid)
            assert seen == expected.keys(), f"Missing successful calls in {path}"
            total += len(seen)
    assert total == 8100
    print("[PASS] 8,100 unique successful judgments matched scheduled call IDs and metadata")


def test_validators():
    # Reject bool masquerading as int, reject float, reject verdict/error_type mismatch
    bad_cases = [
        {"verdict": "faithful", "error_type": "none", "writing_quality_score": True, "faithfulness_score": 5},
        {"verdict": "faithful", "error_type": "none", "writing_quality_score": 4.5, "faithfulness_score": 5},
        {"verdict": "faithful", "error_type": "modality_flip", "writing_quality_score": 4, "faithfulness_score": 5},
        {"verdict": "unverifiable", "error_type": "none", "writing_quality_score": 4, "faithfulness_score": 3},
        {"verdict": "unfaithful", "error_type": "missing_evidence", "writing_quality_score": 4, "faithfulness_score": 2},
    ]
    for bc in bad_cases:
        try:
            rj.validate_exp2a(bc, "ev_holistic")
            raise AssertionError(f"Validator failed to reject invalid payload: {bc}")
        except ValueError:
            pass
    good = {"verdict": "faithful", "error_type": "none", "writing_quality_score": 4, "faithfulness_score": 5, "claim_checks": []}
    rj.validate_exp2a(good, "card_anchored_rubric")
    # Degenerate kappa must return None (not 1.0)
    assert ar.cohens_kappa(["faithful", "faithful"], ["faithful", "faithful"]) is None
    assert abs(ar.cohens_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) - 1.0) < 1e-9
    print("[PASS] Schema validators & degenerate Cohen's kappa regression checks")


def test_formal_summary_consistency():
    sm = json.loads((RESULTS_DIR / "summary_metrics_v2.json").read_text(encoding="utf-8"))
    ledger = sm["ledger"]["formal_totals"]
    assert ledger["ok"] == ledger["scheduled_formal_calls"] == 8100
    assert ledger["unresolved_calls"] == ledger["bad_json"] == 0
    assert sm["exp1a"]["_meta"]["n_families_by_tier"] == {
        "all": 18, "heavy": 15, "heavy_strict_exact_prose": 12, "minimal_control": 9,
    }
    assert sm["exp1b"]["_meta"]["n_identical_pairs"] == 33
    assert sm["exp1b"]["_meta"]["n_differing_pairs"] == 17
    b = sm["exp2b"]
    balanced = b["balanced_3x3_self_preference"]
    assert balanced["n_complete_targets"] == b["_meta"]["n_targets"] == 40
    assert set(balanced["judges_and_generators"]) == PRIMARY | {"deepseek_flash"}
    assert b["_meta"]["reference_original_counts"] == {"cleaned": 18, "rough": 22}
    meta = sm["exp2a"]["_meta"]
    assert meta["n_families"] == 21 and meta["n_common_core_all5_L0_to_L3"] == 100
    dup = meta["l0_duplicate_prompt_sensitivity"]
    assert dup["n_unique_prompts"] == 99 and dup["n_conflicting_pairs"] == 1
    assert dup["n_excluded"] == 2 and dup["n_remaining"] == 98
    judges = sm["exp2a"]["judges"]
    assert set(judges) == set(dup["by_judge"]) == JUDGES
    for name, judge in judges.items():
        role = "independent_primary" if name in PRIMARY else "construction_associated_effort_diagnostic"
        assert judge["judge_role"] == role
        core = judge["matched_common_core_run1_correct"]
        assert set(core) == {"ctx_holistic", "ev_holistic", "ev_holistic_cot", "card_anchored_rubric"}
        assert all(0 <= n <= 100 for n in core.values())
        if name in PRIMARY:
            assert judge["paired_L2_minus_L1_core100"]["delta_acc"] == 0.0
        full = judge["full_200x2"]
        l1, l3 = full["ev_holistic"], full["card_anchored_rubric"]
        paired = judge["paired_L3_minus_L1_full200"]
        assert paired["n_bootstrap_families"] == 21
        for stat in (l1, l3):
            errors = stat["error_decomposition"]
            assert stat["n_calls"] == 400
            assert sum(errors.values()) == 400 - round(stat["verdict_acc"] * 400)
            assert errors["false_accept"] == stat["false_acceptance_count"]
            assert errors["false_reject"] == stat["false_rejection_count"]
        for metric, denom in (("false_acceptance", 320), ("false_rejection", 80)):
            assert l1[metric + "_denom"] == l3[metric + "_denom"] == denom
            delta = (l3[metric + "_count"] - l1[metric + "_count"]) / denom
            lo, hi = paired[metric + "_ci95_family"]
            assert paired["delta_" + metric] == round(delta, 4)
            assert -1 <= lo <= delta <= hi <= 1
        for kind in ("completion_tokens", "reasoning_tokens"):
            ratio = l3["total_" + kind] / l1["total_" + kind]
            assert paired[kind + "_ratio_L3_over_L1"] == round(ratio, 4) > 0
        if name == "gpt_6_2_sol":
            assert l3["clean_source_split"]["human_cleaned"]["faithful_recall"] == 0.96
            key = "unfaithful_unverifiable_confusion"
            assert [stat["error_decomposition"][key] for stat in (l1, l3)] == [17, 22]
    print("[PASS] 8,100/8,100, common_core=100, balanced 3x3=40/40, FA/FR CIs, GPT 17->22, token ratios")


def main():
    if not __debug__:
        raise RuntimeError("Run validation with Python assertions enabled")
    test_manifests()
    test_formal_coverage()
    test_validators()
    test_formal_summary_consistency()
    print("ALL VALIDATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
