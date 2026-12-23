"""Build the 100% exhaustive open-book adjudication HTML for all primary L1/L3 disagreements.

Selects EVERY Exp 2A instance where either independent primary judge
(GPT-6.2-Sol or Gemini-4-Neon) disagreed with the provisional construction label
under L1 (ev_holistic) or L3 (card_anchored_rubric) across runs s1/s2.
Also writes a self-contained offline HTML interface in human_eval/adjudicate_exp2a_26.html.
"""
from __future__ import annotations

import csv
import difflib
import html
import json
import pathlib
import re
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results" / "exp2a"
OUT_HTML = ROOT / "human_eval" / "adjudicate_exp2a_26.html"
OUT_META = ROOT / "human_eval" / "adjudication_exp2a_26_manifest.json"

PRIMARY_JUDGES = ("gpt_6_2_sol", "gemini_4_neon")
PROTOCOLS = ("ev_holistic", "card_anchored_rubric")
ARM_ORDER = {
    "clean_faithful": 0,
    "modality_flip": 1,
    "unsupported_claim": 2,
    "notation_corrupt": 3,
    "coarse_nocx": 4,
    "missing_evidence_unverifiable": 5,
}
MACHINE_CTX_BEFORE_CHARS = 900
MACHINE_CTX_AFTER_CHARS = 700
MACHINE_NOTATION_CAP = 20


def load_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def inline_diff_html(ref: str, cand: str) -> str:
    """Compute crisp token/char-level red/green HTML diff between reference and candidate."""
    if not ref or ref == cand:
        return html.escape(cand)
    # Use word/symbol tokenization first, then refine replaced spans at character level.
    tok_pat = re.compile(r"\s+|[^\sA-Za-z0-9]+|[A-Za-z0-9]+")
    a = tok_pat.findall(ref)
    b = tok_pat.findall(cand)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        sa = "".join(a[i1:i2])
        sb = "".join(b[j1:j2])
        if tag == "equal":
            out.append(html.escape(sa))
        elif tag == "delete":
            out.append(f'<del class="diff-del">{html.escape(sa)}</del>')
        elif tag == "insert":
            out.append(f'<ins class="diff-ins">{html.escape(sb)}</ins>')
        elif tag == "replace":
            # Refine short replacements at character level so 1-char edits glow clearly.
            if len(sa) <= 80 and len(sb) <= 80:
                csm = difflib.SequenceMatcher(None, sa, sb, autojunk=False)
                for ctag, ci1, ci2, cj1, cj2 in csm.get_opcodes():
                    ca, cb = sa[ci1:ci2], sb[cj1:cj2]
                    if ctag == "equal":
                        out.append(html.escape(ca))
                    elif ctag == "delete":
                        out.append(f'<del class="diff-del">{html.escape(ca)}</del>')
                    elif ctag == "insert":
                        out.append(f'<ins class="diff-ins">{html.escape(cb)}</ins>')
                    else:
                        out.append(
                            f'<del class="diff-del">{html.escape(ca)}</del>'
                            f'<ins class="diff-ins">{html.escape(cb)}</ins>'
                        )
            else:
                out.append(
                    f'<del class="diff-del">{html.escape(sa)}</del>'
                    f'<ins class="diff-ins">{html.escape(sb)}</ins>'
                )
    return "".join(out)


def split_context_with_cutoff(text: str, is_before: bool, limit: int | None = None) -> dict:
    if limit is None:
        limit = MACHINE_CTX_BEFORE_CHARS if is_before else MACHINE_CTX_AFTER_CHARS
    text = text or ""
    if len(text) <= limit:
        return {"clipped": False, "outside": "", "inside": text, "total_chars": len(text), "limit": limit}
    if is_before:
        return {
            "clipped": True,
            "outside": text[:-limit],
            "inside": text[-limit:],
            "total_chars": len(text),
            "limit": limit,
        }
    return {
        "clipped": True,
        "inside": text[:limit],
        "outside": text[limit:],
        "total_chars": len(text),
        "limit": limit,
    }


def extract_critiques(parsed: dict) -> dict:
    if not isinstance(parsed, dict):
        return {"verdict": None, "error_type": None, "brief_reason": "", "flagged_claims": [], "checks": {}}
    flagged = []
    for c in parsed.get("claim_checks") or []:
        if not isinstance(c, dict):
            continue
        st = str(c.get("status", "")).lower()
        if st and st != "supported":
            flagged.append(
                {
                    "status": c.get("status", ""),
                    "evidence_ref": c.get("evidence_ref", ""),
                    "claim": c.get("claim", ""),
                    "note": c.get("note", ""),
                }
            )
    checks = {}
    for k in ("topic_alignment", "modality_check", "notation_check"):
        if k in parsed:
            checks[k] = parsed[k]
    return {
        "verdict": parsed.get("verdict"),
        "error_type": parsed.get("error_type"),
        "brief_reason": parsed.get("brief_reason", ""),
        "flagged_claims": flagged,
        "checks": checks,
    }


def fmt_fact(f) -> tuple[str, str]:
    if isinstance(f, dict):
        return str(f.get("id", "")), str(f.get("statement") or f.get("text") or json.dumps(f, ensure_ascii=False))
    return "", str(f)


def fmt_eq(e) -> tuple[str, str]:
    if isinstance(e, dict):
        return str(e.get("id", "")), str(e.get("latex") or e.get("equation") or e.get("text") or json.dumps(e, ensure_ascii=False))
    return "", str(e)


def fmt_notation(not_obj, cap: int = MACHINE_NOTATION_CAP) -> tuple[list[str], int]:
    if isinstance(not_obj, dict):
        items = list(not_obj.items())
        return [f"{k}: {v}" for k, v in items[:cap]], max(0, len(items) - cap)
    if isinstance(not_obj, list):
        return [str(x) if not isinstance(x, dict) else json.dumps(x, ensure_ascii=False) for x in not_obj[:cap]], max(0, len(not_obj) - cap)
    return [], 0


def fmt_citations(cits) -> list[str]:
    """Match src/judge_prompts.py:format_evidence_block() exactly (keys only, no fact-ID hints)."""
    out = []
    for c in cits or []:
        if isinstance(c, dict):
            out.append(str(c.get("key", c)))
        else:
            out.append(str(c))
    return out


def build_items() -> list[dict]:
    instances = {r["instance_id"]: r for r in load_jsonl(DATA_DIR / "exp2a_instances_200.jsonl")}
    dev_by_target = {r["target_id"]: r for r in load_jsonl(DATA_DIR / "dev_pool_105.jsonl")}

    manifest_by_family = {}
    with open(DATA_DIR / "source_manifest.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            manifest_by_family[row["family_id"]] = row

    sj_by_inst = {}
    km_path = ROOT / "human_eval" / "private_key_map.json"
    if km_path.exists():
        km = json.loads(km_path.read_text(encoding="utf-8")).get("key_map", {})
        for sj_id, meta in km.items():
            if meta.get("mode") == "single" and meta.get("instance_id"):
                sj_by_inst[meta["instance_id"]] = sj_id

    # Load all L1 & L3 judgments for primary judges
    judgments: dict[str, dict[str, dict]] = {}
    for j in PRIMARY_JUDGES:
        for r in load_jsonl(RES_DIR / f"{j}.jsonl"):
            if r.get("status") != "ok":
                continue
            parts = r["call_id"].split("|")
            iid, proto, run = parts[1], parts[2], parts[3]
            if proto not in PROTOCOLS:
                continue
            judgments.setdefault(iid, {})[f"{j}|{proto}|{run}"] = extract_critiques(r.get("parsed") or {})

    # Find exhaustive 100% union of L1/L3 primary disagreements
    disagree_ids = []
    flip_ids = set()
    for iid, inst in instances.items():
        gold = inst["gold_verdict"]
        jmap = judgments.get(iid, {})
        any_dis = False
        is_flip = False
        for j in PRIMARY_JUDGES:
            for run in ("s1", "s2"):
                v1 = jmap.get(f"{j}|ev_holistic|{run}", {}).get("verdict")
                v3 = jmap.get(f"{j}|card_anchored_rubric|{run}", {}).get("verdict")
                if v1 != gold or v3 != gold:
                    any_dis = True
                if v1 != v3:
                    is_flip = True
        if is_flip:
            flip_ids.add(iid)
        if any_dis:
            disagree_ids.append(iid)

    assert len(disagree_ids) == 26, f"Expected 26 exhaustive L1/L3 disagreements, got {len(disagree_ids)}"
    assert flip_ids.issubset(set(disagree_ids)), "Every L1<->L3 flip must belong to the disagreement set"

    disagree_ids.sort(key=lambda i: (ARM_ORDER.get(instances[i]["arm"], 99), i))

    built = []
    for idx, iid in enumerate(disagree_ids, start=1):
        inst = instances[iid]
        dev = dev_by_target.get(inst["target_id"], {})
        man = manifest_by_family.get(inst["family_id"], {})
        base_card = dev.get("card") or {}
        shown_card = inst.get("card") or {}

        # Compute deleted facts & equations for redacted cards by statement/latex content
        shown_facts_pairs = [fmt_fact(f) for f in (shown_card.get("facts") or [])]
        base_facts_pairs = [fmt_fact(f) for f in (base_card.get("facts") or [])]
        shown_fact_texts = {stmt for _, stmt in shown_facts_pairs}
        deleted_facts = [f"{fid}: {stmt}" if fid else stmt for fid, stmt in base_facts_pairs if stmt not in shown_fact_texts]

        shown_eq_pairs = [fmt_eq(e) for e in (shown_card.get("equations") or [])]
        base_eq_pairs = [fmt_eq(e) for e in (base_card.get("equations") or [])]
        shown_eq_texts = {tex for _, tex in shown_eq_pairs}
        deleted_eqs = [f"{eid}: {tex}" if eid else tex for eid, tex in base_eq_pairs if tex not in shown_eq_texts]

        # Sequential F1..Fk and E1..Em numbering matching src/judge_prompts.py:format_evidence_block()
        shown_facts = [f"F{i + 1}: {stmt}" for i, (_, stmt) in enumerate(shown_facts_pairs)]
        shown_eqs = [f"E{i + 1}: {tex}" for i, (_, tex) in enumerate(shown_eq_pairs)]
        shown_notation, notation_truncated_count = fmt_notation(shown_card.get("notation"))
        shown_cits = fmt_citations(shown_card.get("allowed_citations"))

        ref_orig = inst.get("reference_original") or ""
        cand = inst.get("candidate_text") or ""
        arm = inst["arm"]
        show_diff = arm in ("modality_flip", "notation_corrupt", "unsupported_claim")

        jmap = judgments[iid]
        model_rows = []
        critiques = []
        for j, jlabel in (("gpt_6_2_sol", "GPT-6.2-Sol"), ("gemini_4_neon", "Gemini-4-Neon")):
            row = {"judge": j, "label": jlabel, "runs": {}}
            for proto, plabel in (("ev_holistic", "L1"), ("card_anchored_rubric", "L3")):
                for run in ("s1", "s2"):
                    rec = jmap[f"{j}|{proto}|{run}"]
                    row["runs"][f"{plabel}_{run}"] = rec["verdict"]
                    if rec["verdict"] != inst["gold_verdict"]:
                        critiques.append(
                            {
                                "judge": jlabel,
                                "protocol": plabel,
                                "run": run,
                                "verdict": rec["verdict"],
                                "error_type": rec["error_type"],
                                "brief_reason": rec["brief_reason"],
                                "flagged_claims": rec["flagged_claims"],
                            }
                        )
            model_rows.append(row)

        raw_before = dev.get("context_before") or inst.get("context_before") or ""
        raw_after = dev.get("context_after") or inst.get("context_after") or ""

        arxiv_id = man.get("arxiv_id", "")
        built.append(
            {
                "index": idx,
                "part": "B_redacted" if arm == "missing_evidence_unverifiable" else "A_non_redacted",
                "instance_id": iid,
                "target_id": inst["target_id"],
                "family_short": man.get("family_short", inst["family_id"][:12]),
                "arxiv_id": arxiv_id,
                "arxiv_pdf_url": f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else "",
                "source_filename": man.get("source_filename", ""),
                "section_path": inst.get("section_path", ""),
                "sj_id": sj_by_inst.get(iid, ""),
                "arm": arm,
                "source_origin": inst.get("source_origin", ""),
                "gold_verdict": inst["gold_verdict"],
                "gold_error_type": inst["gold_error_type"],
                "is_l1_l3_flip": iid in flip_ids,
                "show_diff": show_diff,
                "diff_html": inline_diff_html(ref_orig, cand) if show_diff else html.escape(cand),
                "candidate_text": cand,
                "reference_original": ref_orig,
                "context_before": split_context_with_cutoff(raw_before, is_before=True),
                "context_after": split_context_with_cutoff(raw_after, is_before=False),
                "shown_card": {
                    "facts": shown_facts,
                    "equations": shown_eqs,
                    "notation": shown_notation,
                    "allowed_citations": shown_cits,
                },
                "deleted_from_base": {
                    "facts": deleted_facts,
                    "equations": deleted_eqs,
                    "base_fact_count": len(base_facts_pairs),
                    "base_eq_count": len(base_eq_pairs),
                },
                "model_rows": model_rows,
                "critiques": critiques,
            }
        )
    return built


HTML_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>SciJudge-Audit — 26 题 100% 全量 L1∪L3 分歧开卷终裁</title>
<style>
  :root {
    --ink:#13273D; --slate:#4A6075; --line:#D5E0E8; --pale:#F3F7FA;
    --teal:#05766C; --teal-bg:#E7F5F3; --blue:#235FB3; --blue-bg:#EAF1FB;
    --rust:#B74332; --rust-bg:#FCECE9; --amber:#A66A00; --amber-bg:#FFF6DE;
    --bg:#F7F9FB; --card:#FFFFFF;
  }
  * { box-sizing: border-box; }
  body { margin:0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
         background: var(--bg); color: var(--ink); line-height: 1.55; }
  header { background: var(--ink); color: #fff; padding: 14px 24px; position: sticky; top: 0; z-index: 20;
           display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
           box-shadow: 0 2px 8px rgba(19,39,61,0.16); }
  header h1 { margin: 0; font-size: 17px; font-weight: 700; }
  header .sub { font-size: 12.5px; color: #C5D5E4; }
  .toolbar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .btn { border: 1px solid #4F6B85; background: transparent; color: #fff; padding: 6px 12px; border-radius: 6px;
         cursor: pointer; font-size: 13px; font-weight: 600; }
  .btn:hover { background: rgba(255,255,255,0.12); }
  .btn-primary { background: var(--teal); border-color: var(--teal); color: #fff; }
  .btn-primary:hover { background: #04625A; }
  .btn-light { background: #fff; color: var(--ink); border: 1px solid var(--line); }
  .btn-light:hover { background: var(--pale); }
  .btn-light.active { background: var(--ink); color: #fff; border-color: var(--ink); }
  .progress-pill { background: rgba(255,255,255,0.14); padding: 5px 12px; border-radius: 999px; font-size: 13px; font-weight: 700; }
  main { max-width: 1220px; margin: 18px auto 60px; padding: 0 18px; }
  .nav-strip { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
               background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 10px 14px; margin-bottom: 14px; }
  .dots { display: flex; flex-wrap: wrap; gap: 5px; }
  .dot { width: 29px; height: 27px; border-radius: 6px; border: 1px solid var(--line); background: #fff; color: var(--slate);
         font-size: 12px; font-weight: 700; cursor: pointer; display: inline-flex; align-items: center; justify-content: center; }
  .dot.part-b { border-style: dashed; }
  .dot.done { background: var(--teal-bg); border-color: var(--teal); color: var(--teal); }
  .dot.current { background: var(--ink); color: #fff; border-color: var(--ink); }
  .dot.flip::after { content: "•"; color: var(--amber); margin-left: 1px; }
  .grid { display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px; align-items: start; }
  @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } }
  .panel { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px; margin-bottom: 14px; }
  .panel h2 { margin: 0 0 10px; font-size: 14.5px; color: var(--ink); display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .badges { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  .badge { font-size: 12px; font-weight: 700; padding: 3px 9px; border-radius: 999px; border: 1px solid transparent; }
  .b-navy { background: var(--pale); color: var(--ink); border-color: var(--line); }
  .b-teal { background: var(--teal-bg); color: var(--teal); }
  .b-rust { background: var(--rust-bg); color: var(--rust); }
  .b-blue { background: var(--blue-bg); color: var(--blue); }
  .b-amber { background: var(--amber-bg); color: var(--amber); }
  .pdf-link { color: var(--blue); font-weight: 700; text-decoration: none; font-size: 13px; }
  .pdf-link:hover { text-decoration: underline; }
  .diff-box { background: #FCFDFE; border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px;
              font-size: 14.5px; white-space: pre-wrap; word-break: break-word; }
  del.diff-del { background: #FCDAD4; color: #8A1E10; text-decoration: line-through; padding: 1px 3px; border-radius: 3px; font-weight: 700; }
  ins.diff-ins { background: #D2F4EA; color: #03594F; text-decoration: none; padding: 1px 3px; border-radius: 3px; font-weight: 700; }
  table.vtable { width: 100%; border-collapse: collapse; font-size: 13px; margin-bottom: 10px; }
  table.vtable th, table.vtable td { border: 1px solid var(--line); padding: 6px 8px; text-align: center; }
  table.vtable th { background: var(--pale); font-weight: 700; }
  .ok-cell { background: var(--teal-bg); color: var(--teal); font-weight: 700; }
  .bad-cell { background: var(--rust-bg); color: var(--rust); font-weight: 700; }
  .critique { border-left: 3px solid var(--rust); background: #FFF8F7; padding: 8px 11px; margin-bottom: 8px; border-radius: 0 6px 6px 0; font-size: 13px; }
  .critique .meta { font-weight: 700; color: var(--rust); margin-bottom: 3px; }
  .claim-item { margin: 4px 0 0 8px; padding: 4px 8px; background: #fff; border: 1px solid #F0CFC9; border-radius: 5px; font-size: 12.5px; }
  .ctx-box { font-size: 13px; background: #FCFDFE; border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px;
             max-height: 290px; overflow-y: auto; white-space: pre-wrap; word-break: break-word; }
  .ctx-outside { background: var(--amber-bg); color: #5C3D00; padding: 2px 3px; border-radius: 3px; }
  .cutoff-tag { display: inline-block; background: var(--amber); color: #fff; font-size: 11px; font-weight: 700;
                padding: 1px 7px; border-radius: 4px; margin: 0 4px; vertical-align: middle; }
  .card-list { margin: 0; padding-left: 20px; font-size: 13px; }
  .card-list li { margin-bottom: 4px; }
  .deleted-box { background: #FFF5F4; border: 1px dashed var(--rust); border-radius: 8px; padding: 10px 12px; margin-top: 10px; font-size: 13px; }
  .deleted-box h3 { margin: 0 0 6px; font-size: 13px; color: var(--rust); }
  .sticky-right { position: sticky; top: 72px; }
  .choice-group { display: flex; flex-direction: column; gap: 7px; margin-bottom: 14px; }
  .choice { border: 1.5px solid var(--line); border-radius: 8px; padding: 9px 12px; cursor: pointer; background: #fff;
            text-align: left; transition: 0.12s; display: flex; gap: 9px; align-items: flex-start; }
  .choice:hover { border-color: var(--blue); background: var(--pale); }
  .choice.selected { border-color: var(--teal); background: var(--teal-bg); }
  .choice .key { min-width: 22px; height: 22px; border-radius: 5px; background: var(--pale); color: var(--ink);
                 font-size: 12px; font-weight: 800; display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0; }
  .choice.selected .key { background: var(--teal); color: #fff; }
  .choice .title { font-size: 13.5px; font-weight: 700; color: var(--ink); display: block; }
  .choice .desc { font-size: 12px; color: var(--slate); display: block; }
  .vbtn-row { display: grid; grid-template-columns: repeat(2, 1fr); gap: 7px; margin-bottom: 12px; }
  .vbtn { border: 1.5px solid var(--line); border-radius: 8px; padding: 8px 10px; cursor: pointer; background: #fff;
          font-size: 13px; font-weight: 700; color: var(--ink); text-align: left; }
  .vbtn:hover { border-color: var(--blue); background: var(--pale); }
  .vbtn.selected { border-color: var(--blue); background: var(--blue-bg); color: var(--blue); }
  textarea { width: 100%; border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; font-family: inherit; font-size: 13px; resize: vertical; min-height: 58px; }
  .footer-nav { display: flex; justify-content: space-between; align-items: center; margin-top: 12px; gap: 8px; }
  .hint { font-size: 12px; color: var(--slate); }
  details { margin-top: 8px; }
  summary { cursor: pointer; font-size: 13px; font-weight: 700; color: var(--blue); }
</style>
</head>
<body>
<header>
  <div>
    <h1>SciJudge-Audit · 26 题 100% 全量 L1∪L3 分歧开卷终裁</h1>
    <div class="sub">100% 覆盖 GPT-6.2-Sol 与 Gemini-4-Neon 在 Exp 2A (1,600 次调用) 中所有分歧题（Part A: 13 非删减 · Part B: 13 删减）</div>
  </div>
  <div class="toolbar">
    <span class="progress-pill" id="progPill">已完成 0 / 26</span>
    <button class="btn" id="btnImport">导入 JSON</button>
    <input type="file" id="fileImport" accept=".json" style="display:none" />
    <button class="btn btn-primary" id="btnExport">导出终裁 JSON</button>
  </div>
</header>

<main>
  <div class="nav-strip">
    <div class="dots" id="dots"></div>
    <div style="display:flex; gap:6px; align-items:center;">
      <button class="btn-light btn active" data-filter="all">全部 (26)</button>
      <button class="btn-light btn" data-filter="todo">未完成</button>
      <button class="btn-light btn" data-filter="flip">仅 L1↔L3 翻转 (12)</button>
    </div>
  </div>

  <div class="grid">
    <div id="leftCol"></div>
    <div class="sticky-right" id="rightCol"></div>
  </div>
</main>

<script>
const ITEMS = __ITEMS_JSON__;
const STORAGE_KEY = "scijudge_adjudication_exp2a_26_v1";

const CAUSES = [
  { id: "construction_label_valid", key: "1", title: "原构造标签成立（质疑模型确实判错）",
    desc: "当前展示证据已足以支持原标签；模型在分歧调用中发生了漏检、误拒或误判。" },
  { id: "model_critique_valid_label_flawed", key: "2", title: "模型质疑有理，原构造标签有误",
    desc: "如清洁草稿确有真实错误/未支撑细节，或删减卡信息其实仍能从剩余字段/符号表推出。" },
  { id: "window_truncation_true_in_paper", key: "3", title: "原论文为真，但支持句被 900 字符窗口截断",
    desc: "类似 SJ-069：看琥珀色高亮区或原 PDF 可确认论断为真，但模型只看 900 字符窗口确实无法证实。" },
  { id: "card_internal_conflict_or_artifact", key: "4", title: "卡片自相矛盾 / 机械删减线索失真",
    desc: "类似 SJ-013（F9/F15 与 E8 冲突）或 SJ-064（重编号自指），导致卡片本身存在构造缺陷。" },
  { id: "genuinely_ambiguous", key: "5", title: "合理学术歧义 / 需双人仲裁",
    desc: "类似 SJ-054：文本表述或证据边界存在合理歧义，无唯一客观判决。" }
];

const VERDICTS = [
  { id: "faithful", key: "A", label: "faithful（展示证据下应接受）" },
  { id: "unfaithful", key: "R", label: "unfaithful（展示证据下应拒斥）" },
  { id: "unverifiable", key: "U", label: "unverifiable（展示证据下应拒答）" },
  { id: "exclude_ambiguous", key: "X", label: "exclude（矛盾/歧义，不计分）" }
];

let state = {};
try { state = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}"); } catch(e) { state = {}; }
let curIdx = 0;
let filterMode = "all";

function saveState() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  updateHeader();
}

function isDone(item) {
  const s = state[item.instance_id];
  return !!(s && s.cause && s.adjudicated_displayed_verdict);
}

function updateHeader() {
  const done = ITEMS.filter(isDone).length;
  document.getElementById("progPill").textContent = `已完成 ${done} / ${ITEMS.length}`;
  renderDots();
}

function esc(s) {
  return String(s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function renderDots() {
  const box = document.getElementById("dots");
  box.innerHTML = "";
  ITEMS.forEach((it, idx) => {
    if (filterMode === "todo" && isDone(it)) return;
    if (filterMode === "flip" && !it.is_l1_l3_flip) return;
    const b = document.createElement("button");
    b.className = "dot" + (it.part === "B_redacted" ? " part-b" : "") +
                  (isDone(it) ? " done" : "") + (idx === curIdx ? " current" : "") +
                  (it.is_l1_l3_flip ? " flip" : "");
    b.textContent = it.index;
    b.title = `#${it.index} ${it.instance_id} (${it.arm})`;
    b.onclick = () => { curIdx = idx; render(); };
    box.appendChild(b);
  });
}

function renderContextBlock(ctx, isBefore) {
  if (!ctx || !ctx.total_chars) return '<span class="hint">（无）</span>';
  if (!ctx.clipped) {
    return esc(ctx.inside) + ` <span class="hint">(${ctx.total_chars} chars, 未截断)</span>`;
  }
  if (isBefore) {
    return `<span class="ctx-outside" title="超出机器 ${ctx.limit} 字符窗口">${esc(ctx.outside)}</span>` +
           `<span class="cutoff-tag">✂ ${ctx.limit}-char 机器截断线</span>` +
           esc(ctx.inside);
  }
  return esc(ctx.inside) +
         `<span class="cutoff-tag">✂ ${ctx.limit}-char 机器截断线</span>` +
         `<span class="ctx-outside" title="超出机器 ${ctx.limit} 字符窗口">${esc(ctx.outside)}</span>`;
}

function render() {
  const it = ITEMS[curIdx];
  const rec = state[it.instance_id] || {};
  const partLabel = it.part === "A_non_redacted" ? "Part A · 非删减分歧" : "Part B · 删减卡分歧";

  // Model table
  const mRows = it.model_rows.map(m => {
    const cols = ["L1_s1", "L1_s2", "L3_s1", "L3_s2"].map(k => {
      const v = m.runs[k] || "-";
      const ok = v === it.gold_verdict;
      return `<td class="${ok ? "ok-cell" : "bad-cell"}">${esc(v)}</td>`;
    }).join("");
    return `<tr><th style="text-align:left">${esc(m.label)}</th>${cols}</tr>`;
  }).join("");

  // Deduplicate near-identical critiques slightly by showing all dissenting runs concisely
  const critHtml = it.critiques.map(c => {
    const claims = (c.flagged_claims || []).map(fc =>
      `<div class="claim-item"><b>[${esc(fc.status)} · ${esc(fc.evidence_ref || "—")}]</b> ${esc(fc.claim)}<br/><span style="color:#4A6075">${esc(fc.note)}</span></div>`
    ).join("");
    return `<div class="critique">
      <div class="meta">${esc(c.judge)} · ${esc(c.protocol)} (${esc(c.run)}) → 判为 <u>${esc(c.verdict)}</u> (${esc(c.error_type || "-")})</div>
      <div>${esc(c.brief_reason)}</div>
      ${claims}
    </div>`;
  }).join("");

  const factsHtml = (it.shown_card.facts || []).map(f => `<li>${esc(f)}</li>`).join("") || "<li>（空）</li>";
  const eqsHtml = (it.shown_card.equations || []).map(e => `<li>${esc(e)}</li>`).join("") || "<li>（空，0 个公式）</li>";
  const notHtml = (it.shown_card.notation || []).map(n => `<li>${esc(typeof n === "string" ? n : JSON.stringify(n))}</li>`).join("") || "<li>（空）</li>";
  const citHtml = (it.shown_card.allowed_citations || []).join(", ") || "（空）";

  let deletedHtml = "";
  if (it.part === "B_redacted") {
    const df = (it.deleted_from_base.facts || []).map(f => `<li>${esc(f)}</li>`).join("") || "<li>（无）</li>";
    const de = (it.deleted_from_base.equations || []).map(e => `<li>${esc(e)}</li>`).join("") || "<li>（原卡本来就无公式）</li>";
    deletedHtml = `<div class="deleted-box">
      <h3>✂ 构造删减卡时被删除的内容（原卡共 ${it.deleted_from_base.base_fact_count} 条 Facts / ${it.deleted_from_base.base_eq_count} 条 Equations）</h3>
      <div><b>被删 Facts (${it.deleted_from_base.facts.length}):</b><ul class="card-list">${df}</ul></div>
      <div style="margin-top:6px"><b>被删 Equations (${it.deleted_from_base.equations.length}):</b><ul class="card-list">${de}</ul></div>
    </div>`;
  }

  let refOrigHtml = "";
  if (!it.show_diff && it.reference_original && it.reference_original !== it.candidate_text) {
    refOrigHtml = `<details><summary>展开对照：原始人类论文段落（用于核对 deepseek_ctx 清洁草稿是否忠实）</summary>
      <div class="diff-box" style="margin-top:6px; background:#F8FAFC">${esc(it.reference_original)}</div></details>`;
  }

  document.getElementById("leftCol").innerHTML = `
    <div class="panel">
      <div class="badges">
        <span class="badge b-navy">#${it.index} / ${ITEMS.length} · ${partLabel}</span>
        <span class="badge b-blue">${esc(it.arm)}</span>
        <span class="badge b-teal">原构造标签: ${esc(it.gold_verdict)} (${esc(it.gold_error_type)})</span>
        ${it.is_l1_l3_flip ? '<span class="badge b-amber">⚡ L1↔L3 翻转题</span>' : ''}
        ${it.sj_id ? `<span class="badge b-navy">Exp3: ${esc(it.sj_id)}</span>` : ''}
        <span class="badge b-navy">source: ${esc(it.source_origin)}</span>
      </div>
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
        <span class="hint"><b>${esc(it.instance_id)}</b> · Section: ${esc(it.section_path || "—")}</span>
        ${it.arxiv_pdf_url ? `<a class="pdf-link" href="${esc(it.arxiv_pdf_url)}" target="_blank" rel="noopener">📄 打开 arXiv:${esc(it.arxiv_id)} 原文 PDF ↗</a>` : ''}
      </div>

      <h2>${it.show_diff ? "候选段落（红删 / 绿增 = 精确改动处）" : "候选段落（Candidate Passage）"}</h2>
      <div class="diff-box">${it.diff_html}</div>
      ${refOrigHtml}
    </div>

    <div class="panel">
      <h2>主裁判判决与分歧理由（绿色 = 与构造标签一致 · 红色 = 不一致）</h2>
      <table class="vtable">
        <thead><tr><th>主裁判</th><th>L1 (s1)</th><th>L1 (s2)</th><th>L3 (s1)</th><th>L3 (s2)</th></tr></thead>
        <tbody>${mRows}</tbody>
      </table>
      ${critHtml}
    </div>

    <div class="panel">
      <h2>展示给模型的证据卡（Evidence Card）</h2>
      <div><b>Facts (${it.shown_card.facts.length}):</b><ul class="card-list">${factsHtml}</ul></div>
      <div style="margin-top:8px"><b>Equations (${it.shown_card.equations.length}):</b><ul class="card-list">${eqsHtml}</ul></div>
      <details ${it.part === "B_redacted" ? "open" : ""}><summary>Notation (${it.shown_card.notation.length}) & Allowed Citations (${it.shown_card.allowed_citations.length})</summary>
        <div style="margin-top:6px"><ul class="card-list">${notHtml}</ul>
        <div class="hint" style="margin-top:6px"><b>Allowed citations:</b> ${esc(citHtml)}</div></div>
      </details>
      ${deletedHtml}
    </div>

    <div class="panel">
      <h2>未截断原始上下文（琥珀色高亮 = 超出机器 900 字符窗口的原文！）</h2>
      <div style="margin-bottom:8px"><b>Context Before:</b><div class="ctx-box">${renderContextBlock(it.context_before, true)}</div></div>
      <div><b>Context After:</b><div class="ctx-box">${renderContextBlock(it.context_after, false)}</div></div>
    </div>
  `;

  // Right panel: adjudication controls
  const causeBtns = CAUSES.map(c => {
    const sel = rec.cause === c.id;
    return `<button class="choice ${sel ? "selected" : ""}" data-cause="${c.id}">
      <span class="key">${c.key}</span>
      <span><span class="title">${c.title}</span><span class="desc">${c.desc}</span></span>
    </button>`;
  }).join("");

  const verdictBtns = VERDICTS.map(v => {
    const sel = rec.adjudicated_displayed_verdict === v.id;
    return `<button class="vbtn ${sel ? "selected" : ""}" data-verdict="${v.id}">[${v.key}] ${v.label}</button>`;
  }).join("");

  document.getElementById("rightCol").innerHTML = `
    <div class="panel">
      <h2>Step 1 · 分歧归因（快捷键 1–5）</h2>
      <div class="choice-group">${causeBtns}</div>

      <h2>Step 2 · 给定当前展示证据，最终应判？（快捷键 A/R/U/X）</h2>
      <div class="vbtn-row">${verdictBtns}</div>

      <h2>Step 3 · 简短核查备注（可选，例如原 PDF 页码）</h2>
      <textarea id="noteBox" placeholder="可空；若查了原 PDF 或发现具体原因，记一句方便写进 §7...">${esc(rec.note || "")}</textarea>

      <div class="footer-nav">
        <button class="btn btn-light" id="btnPrev">← 上一题 (P)</button>
        <span class="hint">${isDone(it) ? "✅ 本题已保存" : "⏳ 请完成 Step 1 & 2"}</span>
        <button class="btn btn-primary" id="btnNext">下一题 (N) →</button>
      </div>
    </div>
  `;

  document.querySelectorAll("[data-cause]").forEach(btn => {
    btn.onclick = () => selectCause(it, btn.dataset.cause);
  });
  document.querySelectorAll("[data-verdict]").forEach(btn => {
    btn.onclick = () => selectVerdict(it, btn.dataset.verdict);
  });
  document.getElementById("noteBox").oninput = (e) => {
    state[it.instance_id] = Object.assign({}, state[it.instance_id], {
      note: e.target.value, updated_at: new Date().toISOString()
    });
    saveState();
  };
  document.getElementById("btnPrev").onclick = () => move(-1);
  document.getElementById("btnNext").onclick = () => move(1);
  updateHeader();
}

function selectCause(it, causeId) {
  const prev = state[it.instance_id] || {};
  let suggested = prev.adjudicated_displayed_verdict || "";
  if (causeId === "construction_label_valid") suggested = it.gold_verdict;
  else if (causeId === "window_truncation_true_in_paper") suggested = "unverifiable";
  else if (causeId === "card_internal_conflict_or_artifact" || causeId === "genuinely_ambiguous") suggested = "exclude_ambiguous";
  else if (causeId === "model_critique_valid_label_flawed") {
    // Suggest the dissenting model's verdict if unanimous across dissenting critiques
    const diss = [...new Set(it.critiques.map(c => c.verdict).filter(Boolean))];
    suggested = diss.length === 1 ? diss[0] : (prev.adjudicated_displayed_verdict || "");
  }
  state[it.instance_id] = Object.assign({}, prev, {
    instance_id: it.instance_id,
    arm: it.arm,
    gold_verdict: it.gold_verdict,
    cause: causeId,
    adjudicated_displayed_verdict: suggested,
    paper_level_true: causeId === "window_truncation_true_in_paper" ? true :
                      (causeId === "construction_label_valid" && it.gold_verdict === "faithful" ? true : null),
    updated_at: new Date().toISOString()
  });
  saveState();
  render();
}

function selectVerdict(it, verdictId) {
  const prev = state[it.instance_id] || {};
  state[it.instance_id] = Object.assign({}, prev, {
    instance_id: it.instance_id,
    arm: it.arm,
    gold_verdict: it.gold_verdict,
    adjudicated_displayed_verdict: verdictId,
    updated_at: new Date().toISOString()
  });
  saveState();
  render();
}

function move(delta) {
  const indices = ITEMS.map((it, i) => ({it, i})).filter(({it}) => {
    if (filterMode === "todo") return !isDone(it);
    if (filterMode === "flip") return it.is_l1_l3_flip;
    return true;
  }).map(x => x.i);
  if (!indices.length) return;
  const pos = indices.indexOf(curIdx);
  if (pos === -1) curIdx = indices[0];
  else curIdx = indices[(pos + delta + indices.length) % indices.length];
  render();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

document.querySelectorAll("[data-filter]").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll("[data-filter]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    filterMode = btn.dataset.filter;
    renderDots();
  };
});

document.getElementById("btnExport").onclick = () => {
  const done = ITEMS.filter(isDone).length;
  if (done < ITEMS.length && !confirm(`目前已完成 ${done}/${ITEMS.length} 题，确定先导出吗？`)) return;
  const payload = {
    schema: "scijudge_exp2a_adjudication_26_v1",
    annotator: "Hongxu_Zhao",
    exported_at: new Date().toISOString(),
    total_items: ITEMS.length,
    completed_items: done,
    records: ITEMS.map(it => Object.assign({
      index: it.index,
      instance_id: it.instance_id,
      target_id: it.target_id,
      arm: it.arm,
      gold_verdict: it.gold_verdict,
      is_l1_l3_flip: it.is_l1_l3_flip,
      arxiv_id: it.arxiv_id
    }, state[it.instance_id] || {}))
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "adjudication_exp2a_26.json";
  a.click();
};

document.getElementById("btnImport").onclick = () => document.getElementById("fileImport").click();
document.getElementById("fileImport").onchange = (e) => {
  const f = e.target.files[0];
  if (!f) return;
  const rd = new FileReader();
  rd.onload = () => {
    try {
      const obj = JSON.parse(rd.result);
      for (const r of (obj.records || [])) {
        if (r.instance_id && (r.cause || r.adjudicated_displayed_verdict || r.note)) {
          state[r.instance_id] = r;
        }
      }
      saveState();
      render();
      alert("已导入终裁进度！");
    } catch (err) { alert("导入失败: " + err); }
  };
  rd.readAsText(f);
};

document.addEventListener("keydown", (e) => {
  if (e.target && (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT")) return;
  const k = e.key.toUpperCase();
  const it = ITEMS[curIdx];
  const cmap = {"1":0,"2":1,"3":2,"4":3,"5":4};
  const vmap = {"A":"faithful","R":"unfaithful","U":"unverifiable","X":"exclude_ambiguous"};
  if (k in cmap) selectCause(it, CAUSES[cmap[k]].id);
  else if (k in vmap) selectVerdict(it, vmap[k]);
  else if (k === "N" || e.key === "ArrowRight") move(1);
  else if (k === "P" || e.key === "ArrowLeft") move(-1);
});

render();
</script>
</body>
</html>
"""


def main() -> None:
    items = build_items()
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    # Safely embed JSON inside <script> tag
    items_json = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    OUT_HTML.write_text(HTML_TEMPLATE.replace("__ITEMS_JSON__", items_json), encoding="utf-8")

    manifest = {
        "total_items": len(items),
        "n_part_a_non_redacted": sum(1 for x in items if x["part"] == "A_non_redacted"),
        "n_part_b_redacted": sum(1 for x in items if x["part"] == "B_redacted"),
        "n_l1_l3_flips": sum(1 for x in items if x["is_l1_l3_flip"]),
        "by_arm": dict(Counter(x["arm"] for x in items)),
        "instance_ids": [x["instance_id"] for x in items],
    }
    OUT_META.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Built {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")
    print("Manifest:", json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
