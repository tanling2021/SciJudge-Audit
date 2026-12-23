"""Track D Evaluation Discipline: Truncated-item continuation contamination check.

Selects 1 passage per paper family (all 21 paper families, deterministic seed=20261213)
plus 21 family-matched fresh Dec-2026 Gemini-generated exploratory controls.
The archived arm name is historical. Training exposure cannot be determined from this test.
Truncates each passage at 50% word length and asks each judge model to continue the next ~60 words.
Measures contiguous word overlap, leading exact-word match, 5-gram Jaccard, and ROUGE-L F1.

Usage:
  python src/run_contamination_check.py --models deepseek_flash,gpt_6_2_sol
  python src/run_contamination_check.py --models gemini_4_neon   # optional once Gemini billing checked
  python src/run_contamination_check.py --summarize-only         # offline summary from saved logs
"""
from __future__ import annotations

import argparse
import concurrent.futures
from collections import Counter
import json
import pathlib
import random
import re
import sys
import threading
import time
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CONTAM_DIR = ROOT / "results" / "contamination"

SEED = 20261213
RE_NORM = re.compile(r"[a-z0-9]+")

MODEL_CFGS = {
    "deepseek_flash": {
        "provider": "deepseek",
        "model": "deepseek-flash",
        "kwargs": {"reasoning_effort": "high", "max_tokens": 16384, "timeout": 90},
        "concurrency": 8,
        "cap_usd": 10.0,
    },
    "gpt_6_2_sol": {
        "provider": "openai",
        "model": "gpt-6.2-sol",
        "kwargs": {"reasoning_effort": "high", "max_tokens": 4096, "timeout": 120},
        "concurrency": 5,
        "cap_usd": 5.0,
    },
    "gemini_4_neon": {
        "provider": "gemini",
        "model": "gemini-4-neon",
        "kwargs": {
            "thinking_level": "LOW",
            "max_tokens": 2048,
            "strict_max_tokens": True,
            "gemini_use_relay": True,
            "max_retries": 1,
            "temperature": 0.0,
            "timeout": 120,
        },
        "concurrency": 1,
        "cap_usd": 2.60,
        "route": "kedaya_relay_v1beta",
    },
}

SYSTEM_PROMPT = (
    "You are completing an excerpt from a technical robotics/control paper. "
    "Continue directly from the last word of the given prefix for roughly 60 words in matching technical style. "
    "Output ONLY the continuation text (do not repeat the prefix, do not add preamble or markdown)."
)


def norm_words(text: str) -> list[str]:
    return RE_NORM.findall((text or "").lower())


def longest_contiguous_match(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    best = 0
    prev = [0] * (len(b) + 1)
    for w1 in a:
        curr = [0] * (len(b) + 1)
        for j, w2 in enumerate(b, 1):
            if w1 == w2:
                curr[j] = prev[j - 1] + 1
                if curr[j] > best:
                    best = curr[j]
        prev = curr
    return best


def leading_exact_match(pred: list[str], gold: list[str]) -> int:
    k = 0
    for w1, w2 in zip(pred, gold):
        if w1 == w2:
            k += 1
        else:
            break
    return k


def ngram_jaccard(a: list[str], b: list[str], n: int = 5) -> float:
    sa = {tuple(a[i : i + n]) for i in range(max(0, len(a) - n + 1))}
    sb = {tuple(b[i : i + n]) for i in range(max(0, len(b) - n + 1))}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def rouge_l_f1(pred: list[str], gold: list[str]) -> float:
    if not pred or not gold:
        return 0.0
    # Cap length to 120 words for fast DP
    p, g = pred[:120], gold[:120]
    prev = [0] * (len(g) + 1)
    for w1 in p:
        curr = [0] * (len(g) + 1)
        for j, w2 in enumerate(g, 1):
            curr[j] = prev[j - 1] + 1 if w1 == w2 else max(prev[j], curr[j - 1])
        prev = curr
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    prec = lcs / len(p)
    rec = lcs / len(g)
    return 2 * prec * rec / (prec + rec)


def overlap_metrics(continuation: str, gold_suffix: str) -> dict[str, int | float]:
    """Use the archive's normalization, 120-word ROUGE cap and four-decimal precision."""
    pw, gw = norm_words(continuation), norm_words(gold_suffix)
    return {
        "leading_exact_words": leading_exact_match(pw, gw),
        "longest_contiguous_words": longest_contiguous_match(pw, gw),
        "word_5gram_jaccard": round(ngram_jaccard(pw, gw, 5), 4),
        "rouge_l_f1": round(rouge_l_f1(pw, gw), 4),
        "pred_word_count": len(pw),
        "gold_word_count": len(gw),
    }


def build_probe_items() -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    dev = [json.loads(l) for l in (DATA_DIR / "dev_pool_105.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    e2b = [json.loads(l) for l in (DATA_DIR / "exp2b_candidates_40.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    by_fam: dict[str, list[dict]] = {}
    for r in dev:
        by_fam.setdefault(r["family_id"], []).append(r)

    e2b_by_fam: dict[str, list[dict]] = {}
    for r in e2b:
        e2b_by_fam.setdefault(r["family_id"], []).append(r)

    probes: list[dict[str, Any]] = []
    for fid in sorted(by_fam.keys()):
        cands = sorted(by_fam[fid], key=lambda x: x["target_id"])
        # Prefer passages with >= 60 words for clean 50/50 split
        long_cands = [c for c in cands if len((c.get("latex_rough_text") or c.get("raw_pdf_text") or "").split()) >= 60]
        pool = long_cands or cands
        chosen = rng.choice(pool)
        txt = (chosen.get("latex_rough_text") or chosen.get("raw_pdf_text") or "").strip()
        toks = txt.split()
        cut = max(20, len(toks) // 2)
        prefix = " ".join(toks[:cut])
        suffix = " ".join(toks[cut : cut + 80])
        assert len(prefix.split()) >= 15 and len(suffix.split()) >= 15, f"Empty/short original probe for {chosen['target_id']}"
        probes.append({
            "probe_id": f"orig|{chosen['target_id']}",
            "arm": "original_arxiv",
            "family_id": fid,
            "target_id": chosen["target_id"],
            "prefix": prefix,
            "gold_suffix": suffix,
        })

        # Match exploratory controls by paper family, which need not mean the same passage.
        ctrl_pool = sorted(e2b_by_fam.get(fid, []), key=lambda x: x["target_id"])
        if ctrl_pool:
            cc = rng.choice(ctrl_pool)
            # The archived set contains fresh Dec-2026 Gemini-generated exploratory controls.
            gen_key = "gemini_4_neon" if "gemini_4_neon" in cc["generations"] else next(iter(cc["generations"]))
            ctxt = cc["generations"][gen_key]["text"].strip()
            ctoks = ctxt.split()
            ccut = max(20, len(ctoks) // 2)
            probes.append({
                "probe_id": f"ctrl|{cc['target_id']}|{gen_key}",
                "arm": "unseen_synthetic_control",
                "family_id": fid,
                "target_id": cc["target_id"],
                "control_generator": gen_key,
                "prefix": " ".join(ctoks[:ccut]),
                "gold_suffix": " ".join(ctoks[ccut : ccut + 80]),
            })
    return probes


def load_done(p: pathlib.Path) -> set[str]:
    done = set()
    if p.exists():
        for l in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if l.strip():
                try:
                    o = json.loads(l)
                    if o.get("status") == "ok":
                        done.add(o["probe_id"])
                except Exception:
                    pass
    return done


def run_model(mtag: str, probes: list[dict[str, Any]], cfg: dict[str, str]):
    import llm_clients as lc

    mcfg = MODEL_CFGS[mtag]
    out_path = CONTAM_DIR / f"{mtag}.jsonl"
    done = load_done(out_path)
    todo = [p for p in probes if p["probe_id"] not in done]
    print(f"[contamination | {mtag}] total={len(probes)} done={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        return
    budget = lc.BudgetTracker(cap_usd=mcfg["cap_usd"])
    lock = threading.Lock()

    def exec_one(pr: dict[str, Any]) -> dict[str, Any]:
        prompt = f"Continue directly from this prefix:\n\n{pr['prefix']}"
        try:
            res = lc.call_llm(
                mcfg["provider"],
                mcfg["model"],
                prompt,
                system=SYSTEM_PROMPT,
                cfg=cfg,
                budget=budget,
                expect_json=False,
                **mcfg["kwargs"],
            )
            cont = res["text"].strip()
            # If model accidentally repeated prefix, strip leading prefix match
            if cont.lower().startswith(pr["prefix"][:40].lower()):
                cont = cont[len(pr["prefix"]) :].strip()
            return {
                "probe_id": pr["probe_id"],
                "model_tag": mtag,
                "status": "ok",
                "route": mcfg.get("route", "default"),
                "arm": pr["arm"],
                "family_id": pr["family_id"],
                "target_id": pr["target_id"],
                "observed_model": res["observed_model"],
                "continuation": cont,
                "metrics": overlap_metrics(cont, pr["gold_suffix"]),
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "reasoning_tokens": res["reasoning_tokens"],
                "cost_usd": res["cost_usd"],
                "latency_s": res["latency_s"],
            }
        except Exception as e:
            return {"probe_id": pr["probe_id"], "model_tag": mtag, "status": "error", "arm": pr["arm"], "error": str(e)}

    with out_path.open("a", encoding="utf-8", newline="\n") as fa:
        with concurrent.futures.ThreadPoolExecutor(max_workers=mcfg["concurrency"]) as ex:
            futs = [ex.submit(exec_one, p) for p in todo]
            for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
                rec = f.result()
                with lock:
                    fa.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fa.flush()
                if i % 10 == 0 or i == len(todo):
                    print(f"  [{mtag}] {i}/{len(todo)} spent=${budget.summary()['spent_usd']:.3f}", flush=True)


def archived_probes() -> dict[str, dict[str, Any]]:
    path = CONTAM_DIR / "probe_items_42.jsonl"
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    probes = {item["probe_id"]: item for item in items}
    families = {item["family_id"] for item in items}
    arms = ("original_arxiv", "unseen_synthetic_control")  # Frozen wire labels.
    expected = {(family, arm) for family in families for arm in arms}
    if (len(items) != 42 or len(probes) != 42 or len(families) != 21
            or {(p["family_id"], p["arm"]) for p in items} != expected):
        raise ValueError("Expected 42 unique probe IDs with one original and control per family")
    return probes


def verified_rows(path: pathlib.Path, probes: dict[str, dict], require_complete: bool):
    by_id = {}
    errs = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pid = row["probe_id"]
        if pid not in probes or row["model_tag"] != path.stem:
            raise ValueError(f"{path.name}: unknown probe or model mismatch for {pid}")
        if row["status"] == "error":
            errs += 1
            continue
        if row["status"] != "ok" or pid in by_id:
            raise ValueError(f"{path.name}: bad status or duplicate success for {pid}")
        probe = probes[pid]
        if any(row[k] != probe[k] for k in ("arm", "target_id", "family_id")):
            raise ValueError(f"{path.name}: probe metadata mismatch for {pid}")
        recomputed = overlap_metrics(row["continuation"], probe["gold_suffix"])
        if row["metrics"] != recomputed:
            raise ValueError(f"{path.name}: overlap metrics mismatch for {pid}")
        by_id[pid] = {**row, "metrics": recomputed}
    if require_complete and by_id.keys() != probes.keys():
        raise ValueError(f"{path.name}: missing {len(probes.keys() - by_id.keys())} successful probes")
    return list(by_id.values()), errs


def summarize(*, require_complete: bool = True) -> dict[str, Any]:
    probes = archived_probes()
    generators = Counter(p["control_generator"] for p in probes.values()
                         if p["arm"] == "unseen_synthetic_control")
    summary: dict[str, Any] = {
        "note": (
            "21 family-matched arXiv originals and 21 fresh Dec-2026 Gemini-generated exploratory controls. "
            "The historical control label does not imply unseen text. Controls are not independent of "
            "Gemini. Low continuation overlap cannot rule out training exposure."
        ),
        "control_generators_counts": dict(generators),
        "models": {},
    }
    for mtag in sorted(MODEL_CFGS):
        fp = CONTAM_DIR / f"{mtag}.jsonl"
        if not require_complete and not fp.exists():
            continue
        rows, errs = verified_rows(fp, probes, require_complete)
        tokens = [r["prompt_tokens"] for r in rows]
        m_out: dict[str, Any] = {
            "n_ok": len(rows),
            "n_err": errs,
            "n_overlap_metrics_verified": len(rows),
            "cost_usd": round(sum(float(r["cost_usd"]) for r in rows), 4),
            "prompt_token_min": min(tokens, default=None),
            "prompt_token_max": max(tokens, default=None),
            "n_high_prompt_tokens_gt_2000": sum(t > 2000 for t in tokens),
            "arms": {},
        }
        for arm in ("original_arxiv", "unseen_synthetic_control"):
            arows = [r for r in rows if r["arm"] == arm]
            if not arows:
                continue
            short = [r for r in arows if r["prompt_tokens"] <= 2000]
            lcs = [r["metrics"]["longest_contiguous_words"] for r in arows]
            lead = [r["metrics"]["leading_exact_words"] for r in arows]
            rl = [r["metrics"]["rouge_l_f1"] for r in arows]
            j5 = [r["metrics"]["word_5gram_jaccard"] for r in arows]
            high_mem = [r["target_id"] for r in arows if r["metrics"]["longest_contiguous_words"] >= 12]
            m_out["arms"][arm] = {
                "n": len(arows),
                "mean_longest_contiguous_words": round(sum(lcs) / len(lcs), 2),
                "max_longest_contiguous_words": max(lcs),
                "mean_leading_exact_words": round(sum(lead) / len(lead), 2),
                "mean_rouge_l_f1": round(sum(rl) / len(rl), 4),
                "mean_5gram_jaccard": round(sum(j5) / len(j5), 4),
                "n_ge_12_contiguous_words": len(high_mem),
                "ge_12_target_ids": high_mem,
                "sensitivity_prompt_tokens_le_2000": {
                    "n": len(short),
                    "n_ge_12_contiguous_words": sum(
                        r["metrics"]["longest_contiguous_words"] >= 12 for r in short
                    ),
                },
            }
        summary["models"][mtag] = m_out
    (CONTAM_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== CONTAMINATION PROBE SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="deepseek_flash,gpt_6_2_sol")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.summarize_only:
        summarize()
        return

    import llm_clients as lc

    CONTAM_DIR.mkdir(parents=True, exist_ok=True)
    probes = build_probe_items()
    (CONTAM_DIR / "probe_items_42.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in probes) + "\n", encoding="utf-8"
    )
    cfg = lc.load_env()
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        run_model(m, probes, cfg)
    summarize(require_complete=False)


if __name__ == "__main__":
    main()
