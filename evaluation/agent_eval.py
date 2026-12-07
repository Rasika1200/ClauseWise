"""
Evaluate the Contract Negotiation Agent on 20 fixed scenarios:
17 CUAD v1 commercial contracts (9 negotiated for the buyer, 8 for the vendor) and
3 CFPB credit card agreements (for the cardholder).

Ground truth
- CUAD: a playbook issue is expected when the contract has a CUAD annotation for one of the issue's
  `cuad_categories` (data/playbooks/commercial.json) and the issue applies to the scenario's side.
- Cards: hand labels with verbatim evidence quotes (evaluation/agent_eval_card_labels.json).

Each run is the real agent (Groq gpt-oss-20b, LangGraph graph, default limits), keyword search
(search_mode="bm25", as in the app's demo), and the human-review step auto-approves every grounded
finding. Results are cached per scenario in evaluation/agent_eval_runs/, so the eval can run in
batches across days (Groq free tier: 200K tokens/day, shared with the live app).

    python evaluation/agent_eval.py --list
    python evaluation/agent_eval.py --run 5 --max-tokens 120000     # one batch
    python evaluation/agent_eval.py --report                         # tables -> AGENT_EVALUATION.md
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CUAD_JSON = ROOT / "evaluation/cuad/CUADv1.json"
CARD_LABELS = ROOT / "evaluation/agent_eval_card_labels.json"
RUNS_DIR = ROOT / "evaluation/agent_eval_runs"
SUMMARY_JSON = ROOT / "evaluation/agent_eval_summary.json"
REPORT_MD = ROOT / "evaluation/AGENT_EVALUATION.md"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"

# Clear buyer/vendor relationships only (sponsorship, JV and co-development deals are left out)
CUAD_TITLE_RX = re.compile(r"supply|servic|distribut|licens|manufactur|outsourc|reseller|maintenance|hosting|consult",
                           re.I)
CUAD_MAX_CHARS = 30_000
CUAD_PER_SIDE = {"buyer": 9, "vendor": 8}
EXCLUDE = ("AgapeAtp",)          # the app's demo contract: prompts were tuned on it
EVIDENCE_MATCH = 0.6
INVALID_CALL_MARKERS = ("Bad arguments", "Unknown tool", "is not available now", "already made this exact call twice")


# ── scenarios ────────────────────────────────────────────────────────────────
def _cuad_expected(doc, side, playbook):
    answers = {}
    for qa in doc["paragraphs"][0]["qas"]:
        answers[qa["id"].split("__")[-1]] = [a["text"] for a in qa["answers"]]
    expected = {}
    for issue in playbook["issues"]:
        if side not in issue["sides"]:
            continue
        spans = [t for c in issue.get("cuad_categories", []) for t in answers.get(c, [])]
        if spans:
            expected[issue["key"]] = spans
    return expected


def build_scenarios():
    """The fixed scenario list (deterministic: CUAD contracts are picked in sha1 order)."""
    from modules.agent_tools import load_playbook
    playbook = load_playbook("commercial")
    docs = json.load(open(CUAD_JSON))["data"]
    cands = []
    for doc in docs:
        title, text = doc["title"], doc["paragraphs"][0]["context"]
        if any(x in title for x in EXCLUDE) or not CUAD_TITLE_RX.search(title) or len(text) > CUAD_MAX_CHARS:
            continue
        for side in CUAD_PER_SIDE:
            exp = _cuad_expected(doc, side, playbook)
            if len(exp) >= 2:
                cands.append((hashlib.sha1(f"{title}|{side}".encode()).hexdigest(), title, side, text, exp))
    cands.sort()
    scenarios, used = [], set()
    counts = {s: 0 for s in CUAD_PER_SIDE}
    for _, title, side, text, exp in cands:
        if title in used or counts[side] >= CUAD_PER_SIDE[side]:
            continue
        used.add(title)
        counts[side] += 1
        scenarios.append({"id": f"cuad-{side}-{counts[side]:02d}", "source": "cuad", "title": title,
                          "doc_type": "commercial", "side": side, "text": text, "file": None,
                          "expected": exp})
    labels = json.load(open(CARD_LABELS))
    for s in labels["scenarios"]:
        scenarios.append({"id": s["id"], "source": "cfpb", "title": s["title"], "doc_type": "credit_card",
                          "side": labels["side"], "text": None, "file": s["file"],
                          "expected": {k: [v] for k, v in s["expected"].items()}})
    return scenarios


def load_scenario_text(sc):
    """(contract_name, chunk_texts, full_text) chunked the way the app does."""
    if sc["file"]:
        from modules.doc_processor import extract_text, process_contract
        path = str(ROOT / sc["file"])
        chunks, _ = process_contract(path, chunk_size=500, overlap=80, strategy="semantic")
        full = "\n".join(p["text"] for p in extract_text(path))
    else:
        from modules.doc_processor import process_raw_text
        chunks = process_raw_text(sc["text"], source_file=sc["id"], chunk_size=500, overlap=80, strategy="semantic")
        full = sc["text"]
    return sc["id"], [c.text for c in chunks], full


# ── scoring ──────────────────────────────────────────────────────────────────
def _evidence_match(quote, spans):
    from modules.grounding import norm, quote_coverage
    nq = norm(quote)
    best = 0.0
    for span in spans:
        best = max(best, quote_coverage(quote, norm(span)), quote_coverage(span, nq))
    return best >= EVIDENCE_MATCH


def score_run(sc, res):
    """Per-run metrics from a finished agent result."""
    expected = set(sc["expected"])
    found = {f["playbook_issue"] for f in res["findings"]}
    tp = expected & found
    trace = res.get("trace", [])
    tools = [e for e in trace if e.get("kind") == "tool" and e.get("phase") in ("review", "draft")]
    records = [e for e in tools if e.get("name") == "record_finding"]
    quote_checked = [e for e in records if e.get("grounding")]
    quote_ok = [e for e in quote_checked if e["grounding"] in ("verbatim", "near_verbatim")]
    invalid = [e for e in tools if any(m in e.get("summary", "") for m in INVALID_CALL_MARKERS)]
    names = [e.get("name") for e in tools]
    first_record = names.index("record_finding") if "record_finding" in names else None
    drafter_redlines = {e["args"].get("issue") for e in tools
                        if e["phase"] == "draft" and e["name"] == "draft_redline" and e.get("ok")}
    approved = {f["playbook_issue"] for f in res.get("approved", [])}
    limit = next((e["detail"] for e in trace if e.get("kind") == "limit" and e.get("phase") == "review"), "")
    checks = {
        "searched_before_recording": first_record is None or "search_contract" in names[:first_record],
        "recorded_when_issues_exist": bool(records) or not expected,
        "drafter_redlined_every_approved": (not approved) or approved <= drafter_redlines,
        "drafter_wrote_email": (not approved) or any(e["phase"] == "draft" and e["name"] == "draft_email"
                                                     and e.get("ok") for e in tools),
    }
    return {
        "expected": sorted(expected), "found": sorted(found), "tp": sorted(tp),
        "fp": sorted(found - expected), "fn": sorted(expected - found),
        "evidence_matched": sorted(f["playbook_issue"] for f in res["findings"]
                                   if f["playbook_issue"] in tp and _evidence_match(f["quote"], sc["expected"][f["playbook_issue"]])),
        "record_attempts": len(records), "quote_checked": len(quote_checked), "quote_ok": len(quote_ok),
        "tool_calls": len(tools), "invalid_calls": len(invalid),
        "llm_turns": sum(1 for e in trace if e.get("kind") == "plan"),
        "repaired_turns": sum(1 for e in trace if e.get("kind") == "plan" and e.get("salvaged")),
        "checks": checks,
        "finalize_fallback": any(e.get("kind") == "tool" and e.get("phase") == "finalize" for e in trace),
        "review_limit": limit, "status": res["status"],
        "steps": res["review_steps"] + res["draft_steps"], "tokens": res["tokens"],
        "seconds": res["seconds"], "wall_seconds": res.get("wall_seconds"),
    }


# ── running ──────────────────────────────────────────────────────────────────
def _quota_error(res):
    err = " ".join(e.get("detail", "") for e in res.get("trace", []) if e.get("kind") == "error").lower()
    return res["status"] == "error" and ("rate limit" in err or "rate_limit" in err or "429" in err
                                         or "per day" in err or "tpd" in err)


def run_batch(max_runs, max_tokens, only=None):
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    from modules.agent_tools import AgentContext
    from modules.llm_engine import groq_model
    from modules.negotiation_agent import Limits, run_to_completion

    RUNS_DIR.mkdir(exist_ok=True)
    spent, done = 0, 0
    for sc in build_scenarios():
        out = RUNS_DIR / f"{sc['id']}.json"
        if out.exists() or (only and sc["id"] not in only):
            continue
        if done >= max_runs or spent >= max_tokens:
            break
        name, chunks, full = load_scenario_text(sc)
        ctx = AgentContext(name, chunks, full, sc["doc_type"], sc["side"], search_mode="bm25")
        print(f"▶ {sc['id']}: {sc['title'][:70]} ({sc['side']}, {len(full):,} chars, expected {sorted(sc['expected'])})",
              flush=True)
        t0 = time.time()
        res = run_to_completion(ctx, decisions="approve_all", limits=Limits())
        res["wall_seconds"] = round(time.time() - t0, 1)
        spent += res["tokens"]
        if _quota_error(res):
            print(f"  ✗ stopped: Groq rate limit / daily quota ({res['tokens']} tokens). Not cached; rerun later.")
            break
        sc_meta = {k: v for k, v in sc.items() if k not in ("text",)}
        record = {"scenario": sc_meta, "result": res, "score": score_run(sc, res),
                  "meta": {"date": datetime.datetime.now().isoformat(timespec="seconds"), "model": groq_model(),
                           "search_mode": "bm25", "limits": res.get("limits")}}
        out.write_text(json.dumps(record, indent=1, default=str))
        s = record["score"]
        print(f"  {res['status']} | found {s['found']} | tp {s['tp']} | {s['steps']} steps, {s['tokens']:,} tok, "
              f"{res['wall_seconds']}s", flush=True)
        done += 1
    print(f"Batch done: {done} runs, {spent:,} tokens.")


# ── report ───────────────────────────────────────────────────────────────────
def _pct(n, d):
    return f"{100 * n / d:.1f}%" if d else "n/a"


def aggregate():
    scenarios = build_scenarios()
    runs = []
    for sc in scenarios:
        p = RUNS_DIR / f"{sc['id']}.json"
        if p.exists():
            runs.append(json.loads(p.read_text()))
    S = [r["score"] for r in runs]
    if not S:
        return {"n_runs": 0, "n_scenarios": len(scenarios)}

    def group(rows):
        tp = sum(len(s["tp"]) for s in rows)
        fp = sum(len(s["fp"]) for s in rows)
        fn = sum(len(s["fn"]) for s in rows)
        return {"runs": len(rows), "expected": tp + fn, "found": tp + fp, "tp": tp,
                "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None}

    by = {"all": group(S),
          "cuad_buyer": group([r["score"] for r in runs if r["scenario"]["id"].startswith("cuad-buyer")]),
          "cuad_vendor": group([r["score"] for r in runs if r["scenario"]["id"].startswith("cuad-vendor")]),
          "cards": group([r["score"] for r in runs if r["scenario"]["source"] == "cfpb"])}
    per_issue = {}
    for s in S:
        for k in s["expected"]:
            per_issue.setdefault(k, {"expected": 0, "found_correctly": 0, "false_positive": 0})
            per_issue[k]["expected"] += 1
            per_issue[k]["found_correctly"] += k in s["tp"]
        for k in s["fp"]:
            per_issue.setdefault(k, {"expected": 0, "found_correctly": 0, "false_positive": 0})
            per_issue[k]["false_positive"] += 1
    tp_total = sum(len(s["tp"]) for s in S)
    statuses = {}
    for s in S:
        statuses[s["status"]] = statuses.get(s["status"], 0) + 1
    return {
        "n_runs": len(runs), "n_scenarios": len(scenarios),
        "dates": sorted({r["meta"]["date"][:10] for r in runs}), "model": runs[0]["meta"]["model"],
        "issues": by, "per_issue": per_issue,
        "evidence_match": {"matched": sum(len(s["evidence_matched"]) for s in S), "of_tp": tp_total},
        "quote_grounding": {"ok": sum(s["quote_ok"] for s in S), "checked": sum(s["quote_checked"] for s in S),
                            "record_attempts": sum(s["record_attempts"] for s in S)},
        "ungrounded_reaching_review": sum(1 for r in runs for f in r["result"]["findings"]
                                          if f["grounding"]["status"] not in ("verbatim", "near_verbatim")),
        "tool_calls": {"total": sum(s["tool_calls"] for s in S), "invalid": sum(s["invalid_calls"] for s in S)},
        "repaired": {"turns": sum(s.get("repaired_turns", 0) for s in S), "of": sum(s.get("llm_turns", 0) for s in S)},
        "checks": {k: sum(s["checks"][k] for s in S) for k in S[0]["checks"]},
        "all_checks": sum(all(s["checks"].values()) for s in S),
        "finalize_fallback": sum(s["finalize_fallback"] for s in S),
        "statuses": statuses,
        "review_limits": {k: sum(1 for s in S if s["review_limit"] == k) for k in ("step_limit", "token_budget", "time_limit")},
        "steps": {"mean": mean(s["steps"] for s in S), "median": median(s["steps"] for s in S)},
        "tokens": {"mean": mean(s["tokens"] for s in S), "median": median(s["tokens"] for s in S),
                   "total": sum(s["tokens"] for s in S)},
        "seconds_in_nodes": {"mean": mean(s["seconds"] for s in S), "median": median(s["seconds"] for s in S)},
        "wall_seconds": {"mean": mean(s["wall_seconds"] for s in S), "median": median(s["wall_seconds"] for s in S),
                         "max": max(s["wall_seconds"] for s in S)},
        "runs": [{"id": r["scenario"]["id"], "title": r["scenario"]["title"], "side": r["scenario"]["side"],
                  **{k: r["score"][k] for k in ("expected", "found", "tp", "fp", "fn", "status", "steps", "tokens",
                                                 "wall_seconds", "quote_ok", "quote_checked")}} for r in runs],
    }


def render_tables(a):
    if not a.get("n_runs"):
        return "_No runs yet._"
    f = lambda x: "n/a" if x is None else f"{x:.2f}"
    L = [f"Runs: **{a['n_runs']} of {a['n_scenarios']}** scenarios · model `{a['model']}` · run dates "
         f"{', '.join(a['dates'])}. Generated by `python evaluation/agent_eval.py --report`.", "",
         "**Issue detection** (micro-averaged over runs; an issue counts once per run)", "",
         "| Group | Runs | Expected | Found | Correct | Precision | Recall |", "|---|---|---|---|---|---|---|"]
    names = {"all": "All", "cuad_buyer": "CUAD · buyer", "cuad_vendor": "CUAD · vendor", "cards": "Card agreements · cardholder"}
    for k, label in names.items():
        g = a["issues"][k]
        if g["runs"]:
            L.append(f"| {label} | {g['runs']} | {g['expected']} | {g['found']} | {g['tp']} | {f(g['precision'])} | {f(g['recall'])} |")
    qg, tc, n = a["quote_grounding"], a["tool_calls"], a["n_runs"]
    L += ["", "**Grounding, tools and reliability**", "", "| Metric | Value |", "|---|---|",
          f"| Quotes that passed the grounding check (record_finding attempts) | {qg['ok']} / {qg['checked']} ({_pct(qg['ok'], qg['checked'])}) |",
          f"| Ungrounded findings that reached human review | {a['ungrounded_reaching_review']} |",
          f"| Correct findings whose quote matches the annotated evidence | {a['evidence_match']['matched']} / {a['evidence_match']['of_tp']} ({_pct(a['evidence_match']['matched'], a['evidence_match']['of_tp'])}) |",
          f"| Valid tool calls (known tool, valid arguments, not a refused repeat) | {tc['total'] - tc['invalid']} / {tc['total']} ({_pct(tc['total'] - tc['invalid'], tc['total'])}) |",
          f"| LLM turns whose malformed tool-call JSON was repaired (Groq `tool_use_failed`) | {a['repaired']['turns']} / {a['repaired']['of']} ({_pct(a['repaired']['turns'], a['repaired']['of'])}) |"]
    labels = {"searched_before_recording": "Searched before its first finding",
              "recorded_when_issues_exist": "Recorded at least one finding when issues exist",
              "drafter_redlined_every_approved": "Drafter redlined every approved finding itself",
              "drafter_wrote_email": "Drafter wrote the email itself"}
    for k, label in labels.items():
        L.append(f"| Tool selection: {label} | {a['checks'][k]} / {n} ({_pct(a['checks'][k], n)}) |")
    L += [f"| Tool selection: all four checks | {a['all_checks']} / {n} ({_pct(a['all_checks'], n)}) |",
          f"| Runs where finalize had to draft what the drafter skipped | {a['finalize_fallback']} / {n} |",
          f"| Failed runs (status `error`) | {a['statuses'].get('error', 0)} / {n} |",
          f"| Review stopped by step limit / token budget / time limit | {a['review_limits']['step_limit']} / "
          f"{a['review_limits']['token_budget']} / {a['review_limits']['time_limit']} of {n} |",
          f"| LLM decisions per run (mean / median) | {a['steps']['mean']:.1f} / {a['steps']['median']:.0f} |",
          f"| Tokens per run (mean / median) | {a['tokens']['mean']:,.0f} / {a['tokens']['median']:,.0f} |",
          f"| Wall-clock seconds per run (mean / median / max) | {a['wall_seconds']['mean']:.0f} / {a['wall_seconds']['median']:.0f} / {a['wall_seconds']['max']:.0f} |",
          "", "**Per issue**", "", "| Playbook issue | Expected | Found correctly | False positives |", "|---|---|---|---|"]
    for k, v in sorted(a["per_issue"].items(), key=lambda kv: -kv[1]["expected"]):
        L.append(f"| `{k}` | {v['expected']} | {v['found_correctly']} | {v['false_positive']} |")
    L += ["", "**Per run**", "", "| Scenario | Side | Expected | Found | Missed | Extra | Status | Steps | Tokens | Seconds |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in a["runs"]:
        L.append(f"| {r['id']} | {r['side']} | {len(r['expected'])} | {len(r['tp'])} | {', '.join(r['fn']) or '–'} | "
                 f"{', '.join(r['fp']) or '–'} | {r['status']} | {r['steps']} | {r['tokens']:,} | {r['wall_seconds']:.0f} |")
    return "\n".join(L)


def write_report():
    a = aggregate()
    SUMMARY_JSON.write_text(json.dumps(a, indent=1, default=str))
    tables = render_tables(a)
    text = REPORT_MD.read_text() if REPORT_MD.exists() else f"# Agent evaluation\n\n{START}\n{END}\n"
    if START not in text:
        text += f"\n{START}\n{END}\n"
    head, rest = text.split(START, 1)
    tail = rest.split(END, 1)[1]
    REPORT_MD.write_text(f"{head}{START}\n{tables}\n{END}{tail}")
    print(tables)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--run", type=int, default=0, help="run up to N scenarios that are not cached yet")
    ap.add_argument("--max-tokens", type=int, default=120_000, help="stop starting runs after this many tokens")
    ap.add_argument("--only", nargs="*", help="scenario ids")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.list:
        for sc in build_scenarios():
            mark = "✓" if (RUNS_DIR / f"{sc['id']}.json").exists() else " "
            print(f"{mark} {sc['id']:16} {sc['side']:10} {sorted(sc['expected'])}  {sc['title'][:60]}")
    if args.run:
        run_batch(args.run, args.max_tokens, set(args.only or []))
    if args.report:
        write_report()


if __name__ == "__main__":
    main()
