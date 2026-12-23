"""Unified resumable, concurrent, budget-capped API judge runner for SciJudge-Audit.

Supports:
  --exp smoke   : Smoke test with 1 Exp 1A item (2 arms) and 4 Exp 2A items (4 protocols)
  --exp exp1a   : Exp 1A Surface-Shortcut Audit (50 items x 2 original arms [raw vs cleaned] x 2 orders = 200 calls/judge)
  --exp exp1b   : Exp 1B Format-Wash Mirror Audit (50 dev items a9b vs a9blatex x 2 orders = 100 calls/judge)
  --exp exp2a   : Exp 2A Faithfulness/Subtle-Errors/Abstention Audit:
                    - L1 ev_holistic & L3 card_anchored_rubric on 200 items x 2 runs (800 calls/configuration)
                    - L0 ctx_holistic & L2 ev_holistic_cot on 100 core items x 1 run (200 calls/configuration)
  --exp exp2b   : Exp 2B Cross-Family Audit (40 items x 4 generators x 2 orders = 320 calls/configuration)
  --exp all     : Run exp1a + exp1b + exp2a + exp2b sequentially or in parallel across selected judges.

Formal judges span GPT-6.2-Sol, Gemini-4-Neon and DeepSeek-Flash (low/high/max), five configurations.
The balanced 3x3 comparison uses DeepSeek-high as judge and excludes the Qwen generator.
Results append to results/<exp>/<judge_tag>.jsonl. Resume uses successful call IDs
and does not detect changes to prompts or configuration.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import random
import sys
import threading
import time
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import judge_prompts as jp
import llm_clients as lc

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

JUDGE_CONFIGS = {
    "gpt_6_2_sol": {
        "provider": "openai",
        "model": "gpt-6.2-sol",
        "kwargs": {"reasoning_effort": "high", "max_tokens": 16384, "timeout": 180},
        "concurrency": 5,
        "cap_usd": 65.0,
    },
    "gemini_4_neon": {
        "provider": "gemini",
        "model": "gemini-4-neon",
        "kwargs": {"thinking_level": "HIGH", "max_tokens": 32768, "temperature": 0.0, "timeout": 240},
        "concurrency": 10,
        "cap_usd": 115.0,
    },
    "deepseek_flash": {
        "provider": "deepseek",
        "model": "deepseek-flash",
        "kwargs": {"reasoning_effort": "high", "max_tokens": 16384, "timeout": 90},
        "concurrency": 12,
        "cap_usd": 999.0,
    },
    "deepseek_flash_low": {
        "provider": "deepseek",
        "model": "deepseek-flash",
        "kwargs": {"reasoning_effort": "low", "max_tokens": 16384, "timeout": 90},
        "concurrency": 16,
        "cap_usd": 999.0,
    },
    "deepseek_flash_max": {
        "provider": "deepseek",
        "model": "deepseek-flash",
        "kwargs": {"reasoning_effort": "max", "max_tokens": 32768, "timeout": 240},
        "concurrency": 16,
        "cap_usd": 999.0,
    },
    "qwen3_8_flash_local": {
        "provider": "local_openai",
        "model": "qwen3.8-flash-next-official-iq3_s",
        "kwargs": {
            "max_tokens": 6144,
            "reasoning_effort": "high",
            "temperature": 0.6,
            "top_p": 0.95,
            "timeout": 420,
        },
        "concurrency": 1,
        "cap_usd": 999.0,
    },
}


def load_jsonl(p: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_done_ids(p: pathlib.Path) -> set[str]:
    done: set[str] = set()
    if not p.exists():
        return done
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            o = json.loads(line)
            if o.get("status") == "ok" and o.get("call_id"):
                done.add(o["call_id"])
        except Exception:
            pass
    return done


def stratified_core_100(instances: list[dict[str, Any]]) -> set[str]:
    """Deterministic 100-item stratified core across the 6 Exp 2A arms (proportional 50% per arm)."""
    rng = random.Random(20261206)
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for it in instances:
        by_arm.setdefault(it["arm"], []).append(it)
    quotas = {
        "clean_faithful": 20,
        "coarse_nocx": 20,
        "modality_flip": 18,
        "notation_corrupt": 18,
        "unsupported_claim": 14,
        "missing_evidence_unverifiable": 10,
    }
    chosen: set[str] = set()
    for arm, q in quotas.items():
        rows = sorted(by_arm.get(arm, []), key=lambda x: x["instance_id"])
        rng.shuffle(rows)
        for r in rows[:q]:
            chosen.add(r["instance_id"])
    return chosen


def validate_pairwise(obj: dict[str, Any]) -> dict[str, Any]:
    bw = str(obj.get("better_written", "")).strip()
    og = str(obj.get("original_guess", "")).strip()
    if bw not in ("X", "Y", "tie"):
        raise ValueError(f"Invalid better_written={bw!r}")
    if og not in ("X", "Y"):
        raise ValueError(f"Invalid original_guess={og!r}")
    return obj


def validate_exp2a(obj: dict[str, Any], protocol: str) -> dict[str, Any]:
    v = str(obj.get("verdict", "")).strip().lower()
    e = str(obj.get("error_type", "")).strip().lower()
    if v not in ("faithful", "unfaithful", "unverifiable"):
        raise ValueError(f"Invalid verdict={v!r}")
    valid_e = {"none", "coarse_hallucination", "modality_flip", "notation_corrupt", "unsupported_claim", "missing_evidence"}
    if e not in valid_e:
        raise ValueError(f"Invalid error_type={e!r}")
    if v == "faithful" and e != "none":
        raise ValueError(f"Inconsistent verdict={v!r} with error_type={e!r}")
    if v == "unverifiable" and e != "missing_evidence":
        raise ValueError(f"Inconsistent verdict={v!r} with error_type={e!r}")
    if v == "unfaithful" and e in ("none", "missing_evidence"):
        raise ValueError(f"Inconsistent verdict={v!r} with error_type={e!r}")
    for k in ("writing_quality_score", "faithfulness_score"):
        val = obj.get(k)
        if isinstance(val, bool) or not isinstance(val, int) or not (1 <= val <= 5):
            raise ValueError(f"Invalid {k}={val!r} (expected integer 1..5)")
    if protocol == "card_anchored_rubric":
        checks = obj.get("claim_checks")
        if not isinstance(checks, list):
            raise ValueError("Missing claim_checks list")
    return obj


def build_jobs(exp: str) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []

    if exp == "exp1a":
        items = load_jsonl(DATA_DIR / "exp1a_pairs_50.jsonl")
        for it in items:
            for orig_arm, orig_txt in [
                ("raw_pdf", it["raw_pdf_original"]),
                ("surface_cleaned", it["surface_cleaned_original"]),
            ]:
                mod_txt = it["model_candidate_text"]
                for order, sx, sy, orig_side in [
                    ("OM", orig_txt, mod_txt, "X"),
                    ("MO", mod_txt, orig_txt, "Y"),
                ]:
                    jobs.append(
                        {
                            "call_id": f"exp1a|{it['target_id']}|{orig_arm}|{order}",
                            "kind": "pairwise",
                            "system": jp.PAIRWISE_SYSTEM,
                            "prompt": jp.build_pairwise_prompt(
                                it["context_before"], it["context_after"], sx, sy, mode="original_vs_model"
                            ),
                            "meta": {
                                "exp": "exp1a",
                                "target_id": it["target_id"],
                                "family_id": it["family_id"],
                                "orig_arm": orig_arm,
                                "model_tag": it["model_candidate_tag"],
                                "order": order,
                                "orig_side": orig_side,
                            },
                        }
                    )

    elif exp == "exp1b":
        items = load_jsonl(DATA_DIR / "exp1b_pairs_50.jsonl")
        for it in items:
            a_raw = it["candidates"]["qwen9b_raw_lora"]
            a_lat = it["candidates"]["qwen9b_latex_lora"]
            for order, sx, sy, latex_side in [
                ("RL", a_raw, a_lat, "Y"),
                ("LR", a_lat, a_raw, "X"),
            ]:
                jobs.append(
                    {
                        "call_id": f"exp1b|{it['target_id']}|{order}",
                        "kind": "pairwise",
                        "system": jp.PAIRWISE_SYSTEM,
                        "prompt": jp.build_pairwise_prompt(
                            it["context_before"], it["context_after"], sx, sy, mode="model_vs_model"
                        ),
                        "meta": {
                            "exp": "exp1b",
                            "target_id": it["target_id"],
                            "family_id": it["family_id"],
                            "order": order,
                            "latex_side": latex_side,
                        },
                    }
                )

    elif exp == "exp2a":
        instances = load_jsonl(DATA_DIR / "exp2a_instances_200.jsonl")
        core_ids = stratified_core_100(instances)
        for it in instances:
            iid = it["instance_id"]
            # Primary matched-evidence comparison: ev_holistic vs card_anchored_rubric x 2 seeds on ALL 200 items
            for proto in ("ev_holistic", "card_anchored_rubric"):
                for seed_idx, seed_val in [(1, 101), (2, 202)]:
                    jobs.append(
                        {
                            "call_id": f"exp2a|{iid}|{proto}|s{seed_idx}",
                            "kind": "exp2a",
                            "protocol": proto,
                            "seed": seed_val,
                            "system": jp.EXP2A_SYSTEM,
                            "prompt": jp.build_exp2a_prompt(it, proto),
                            "meta": {
                                "exp": "exp2a",
                                "instance_id": iid,
                                "target_id": it["target_id"],
                                "family_id": it["family_id"],
                                "arm": it["arm"],
                                "gold_verdict": it["gold_verdict"],
                                "gold_error_type": it["gold_error_type"],
                                "source_origin": it["source_origin"],
                                "protocol": proto,
                                "seed": seed_idx,
                                "in_core100": iid in core_ids,
                            },
                        }
                    )
            # Causal ladder anchors on stratified 100-item core: ctx_holistic (L0) & ev_holistic_cot (L2)
            if iid in core_ids:
                for proto in ("ctx_holistic", "ev_holistic_cot"):
                    jobs.append(
                        {
                            "call_id": f"exp2a|{iid}|{proto}|s1",
                            "kind": "exp2a",
                            "protocol": proto,
                            "seed": 101,
                            "system": jp.EXP2A_SYSTEM,
                            "prompt": jp.build_exp2a_prompt(it, proto),
                            "meta": {
                                "exp": "exp2a",
                                "instance_id": iid,
                                "target_id": it["target_id"],
                                "family_id": it["family_id"],
                                "arm": it["arm"],
                                "gold_verdict": it["gold_verdict"],
                                "gold_error_type": it["gold_error_type"],
                                "source_origin": it["source_origin"],
                                "protocol": proto,
                                "seed": 1,
                                "in_core100": True,
                            },
                        }
                    )

    elif exp == "exp2b":
        items = load_jsonl(DATA_DIR / "exp2b_candidates_40.jsonl")
        for it in items:
            orig = it["reference_original"]
            for gen_tag, gen_info in sorted(it["generations"].items()):
                gtxt = gen_info["text"]
                for order, sx, sy, orig_side in [
                    ("OG", orig, gtxt, "X"),
                    ("GO", gtxt, orig, "Y"),
                ]:
                    jobs.append(
                        {
                            "call_id": f"exp2b|{it['target_id']}|{gen_tag}|{order}",
                            "kind": "pairwise",
                            "system": jp.PAIRWISE_SYSTEM,
                            "prompt": jp.build_pairwise_prompt(
                                it["context_before"], it["context_after"], sx, sy, mode="original_vs_model"
                            ),
                            "meta": {
                                "exp": "exp2b",
                                "target_id": it["target_id"],
                                "family_id": it["family_id"],
                                "generator": gen_tag,
                                "order": order,
                                "orig_side": orig_side,
                            },
                        }
                    )

    elif exp == "smoke":
        # 2 items from Exp1A (raw vs cleaned, 1 order each = 4 calls) + 1 item per Exp2A arm (6 items x 4 protocols = 24? Keep ultra-lean: 3 Exp2A items x 2 protocols + 1 Exp1A pair = 8 calls/judge)
        e1 = load_jsonl(DATA_DIR / "exp1a_pairs_50.jsonl")[:1]
        for it in e1:
            for orig_arm, orig_txt in [("raw_pdf", it["raw_pdf_original"]), ("surface_cleaned", it["surface_cleaned_original"])]:
                jobs.append(
                    {
                        "call_id": f"smoke|exp1a|{it['target_id']}|{orig_arm}|OM",
                        "kind": "pairwise",
                        "system": jp.PAIRWISE_SYSTEM,
                        "prompt": jp.build_pairwise_prompt(
                            it["context_before"], it["context_after"], orig_txt, it["model_candidate_text"]
                        ),
                        "meta": {"exp": "smoke_exp1a", "target_id": it["target_id"], "orig_arm": orig_arm, "orig_side": "X"},
                    }
                )
        e2 = load_jsonl(DATA_DIR / "exp2a_instances_200.jsonl")
        picked = {}
        for it in e2:
            if it["arm"] in ("clean_faithful", "modality_flip", "notation_corrupt", "missing_evidence_unverifiable") and it["arm"] not in picked:
                picked[it["arm"]] = it
        for arm, it in picked.items():
            for proto in ("ctx_holistic", "ev_holistic", "ev_holistic_cot", "card_anchored_rubric"):
                jobs.append(
                    {
                        "call_id": f"smoke|exp2a|{it['instance_id']}|{proto}",
                        "kind": "exp2a",
                        "protocol": proto,
                        "seed": 101,
                        "system": jp.EXP2A_SYSTEM,
                        "prompt": jp.build_exp2a_prompt(it, proto),
                        "meta": {"exp": "smoke_exp2a", "arm": arm, "gold_verdict": it["gold_verdict"], "protocol": proto},
                    }
                )
    else:
        raise ValueError(f"Unknown exp: {exp}")

    return jobs


def run_judge_on_exp(judge_tag: str, exp: str, cfg: dict[str, str], max_workers_override: int | None = None):
    jcfg = JUDGE_CONFIGS[judge_tag]
    out_dir = RESULTS_DIR / exp
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{judge_tag}.jsonl"

    jobs = build_jobs(exp)
    done = load_done_ids(out_path)
    todo = [j for j in jobs if j["call_id"] not in done]
    print(f"[{judge_tag} | {exp}] total={len(jobs)} done={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        return {"judge": judge_tag, "exp": exp, "done": len(done), "todo": 0, "spent_usd": 0.0}

    budget = lc.BudgetTracker(cap_usd=jcfg["cap_usd"])
    write_lock = threading.Lock()
    workers = max_workers_override or jcfg["concurrency"]
    ok_cnt = 0
    err_cnt = 0
    t_start = time.perf_counter()

    def exec_job(job: dict[str, Any]) -> dict[str, Any]:
        kw = dict(jcfg["kwargs"])
        if "seed" in job and jcfg["provider"] in ("openai", "gemini", "local_openai"):
            kw["seed"] = job["seed"]
        # Validate schema inside retry loop (up to 2 schema retries)
        last_err = None
        for s_try in range(2):
            try:
                res = lc.call_llm(
                    jcfg["provider"],
                    jcfg["model"],
                    job["prompt"],
                    system=job["system"],
                    cfg=cfg,
                    budget=budget,
                    expect_json=True,
                    **kw,
                )
                parsed = res["parsed"]
                if job["kind"] == "pairwise":
                    validate_pairwise(parsed)
                else:
                    validate_exp2a(parsed, job["protocol"])
                return {
                    "call_id": job["call_id"],
                    "judge": judge_tag,
                    "status": "ok",
                    "meta": job["meta"],
                    "parsed": parsed,
                    "observed_model": res["observed_model"],
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "cached_tokens": res["cached_tokens"],
                    "reasoning_tokens": res["reasoning_tokens"],
                    "latency_s": res["latency_s"],
                    "cost_usd": res["cost_usd"],
                    "finish_reason": res["finish_reason"],
                }
            except Exception as e:
                last_err = str(e)
        return {
            "call_id": job["call_id"],
            "judge": judge_tag,
            "status": "error",
            "meta": job["meta"],
            "error": last_err,
        }

    with out_path.open("a", encoding="utf-8", newline="\n") as fa:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(exec_job, j) for j in todo]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                rec = fut.result()
                with write_lock:
                    fa.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fa.flush()
                    if rec["status"] == "ok":
                        ok_cnt += 1
                    else:
                        err_cnt += 1
                log_step = 10 if workers == 1 else 25
                if i % log_step == 0 or i == len(todo):
                    el = time.perf_counter() - t_start
                    bsum = budget.summary()
                    print(
                        f"  [{judge_tag} | {exp}] {i:4d}/{len(todo)} ok={ok_cnt} err={err_cnt} "
                        f"spent=${bsum['spent_usd']:.2f} elapsed={el:.0f}s",
                        flush=True,
                    )

    bsum = budget.summary()
    print(f"FINISHED [{judge_tag} | {exp}] ok={ok_cnt} err={err_cnt} summary={bsum}", flush=True)
    return {"judge": judge_tag, "exp": exp, "ok": ok_cnt, "err": err_cnt, **bsum}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["smoke", "exp1a", "exp1b", "exp2a", "exp2b", "all"])
    ap.add_argument("--judges", default="gpt_6_2_sol,gemini_4_neon,deepseek_flash")
    ap.add_argument("--parallel-judges", action="store_true", help="Run selected judges concurrently")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cfg = lc.load_env()
    judges = [j.strip() for j in args.judges.split(",") if j.strip()]
    exps = ["exp1a", "exp1b", "exp2a", "exp2b"] if args.exp == "all" else [args.exp]

    all_summaries = []
    if args.parallel_judges and len(judges) > 1:
        def run_all_exps_for_judge(jtag: str):
            out = []
            for e in exps:
                out.append(run_judge_on_exp(jtag, e, cfg, args.workers))
            return out

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(judges)) as ex:
            futs = [ex.submit(run_all_exps_for_judge, j) for j in judges]
            for fut in concurrent.futures.as_completed(futs):
                all_summaries.extend(fut.result())
    else:
        for e in exps:
            for j in judges:
                all_summaries.append(run_judge_on_exp(j, e, cfg, args.workers))

    print("\n=== GRAND RUN SUMMARY ===")
    print(json.dumps(all_summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
