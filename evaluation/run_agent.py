"""
Run the Contract Negotiation Agent from the command line.

    python evaluation/run_agent.py data/demo_contracts/OpenAI-AMD.pdf --doc-type commercial --side buyer
    python evaluation/run_agent.py contract.pdf --side vendor --save evaluation/agent_runs/run.json

The human-review step auto-approves every grounded finding (use --reject-all to test that path).
Needs GROQ_API_KEY. Uses about 10-30K Groq tokens per run (free tier: 200K tokens/day).
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_contract(path: str, index: bool = True):
    """Chunk a contract like the Upload page does and (optionally) index it for hybrid search.
    Returns (contract_name, chunk_texts, full_text)."""
    from modules.doc_processor import extract_text, process_contract
    name = Path(path).name
    chunks, _ = process_contract(path, chunk_size=500, overlap=80, strategy="semantic")
    for c in chunks:
        c.source_file = name
    if index:
        from modules.clause_matcher import match_chunks
        from modules.embedder import index_chunks
        index_chunks(chunks, topic_labels=match_chunks([c.text for c in chunks]))
    full_text = "\n".join(p["text"] for p in extract_text(path))
    return name, [c.text for c in chunks], full_text


def print_event(ev):
    if ev["type"] == "interrupt":
        print(f"  ⏸  human review: {len(ev['value']['findings'])} findings, {len(ev['value']['flagged'])} flagged")
        return
    e = ev["event"]
    k = e["kind"]
    if k == "plan":
        print(f"  → {e['phase']:6} plan: {e['decision']} {json.dumps(e['args'])[:110]}  ({e['ms']} ms, {e['tokens']} tok)")
    elif k == "tool":
        mark = "✓" if e["ok"] else "✗"
        print(f"    {mark} {e['name']}: {e['summary'][:120]}  ({e['ms']} ms, {e['tokens']} tok)")
    else:
        print(f"  • {k}: {e.get('detail') or e.get('status', '')}")


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("contract")
    ap.add_argument("--doc-type", default="commercial")
    ap.add_argument("--side", default="buyer")
    ap.add_argument("--bm25", action="store_true",
                    help="keyword search only, no vector index (what the app's demo button does)")
    ap.add_argument("--reject-all", action="store_true")
    ap.add_argument("--save", help="write the full result (trace, findings, redlines, email) to this JSON file")
    ap.add_argument("--record", action="store_true", help="add the metadata the app's replay button shows")
    args = ap.parse_args()

    from modules.agent_tools import AgentContext
    from modules.negotiation_agent import run_to_completion

    name, chunk_texts, full_text = load_contract(args.contract, index=not args.bm25)
    ctx = AgentContext(name, chunk_texts, full_text, args.doc_type, args.side,
                       search_mode="bm25" if args.bm25 else "hybrid")
    print(f"{name}: {len(chunk_texts)} chunks, {len(full_text):,} chars, side={args.side}")
    decisions = {} if args.reject_all else "approve_all"
    r = run_to_completion(ctx, decisions=decisions, on_event=print_event)

    print(f"\nStatus: {r['status']} | steps {r['review_steps']}+{r['draft_steps']} | "
          f"{r['tokens']:,} tokens | {r['seconds']:.1f}s in nodes")
    for f in r["findings"]:
        print(f"  {f['id']} [{f['severity']}] {f['label']} ({f['grounding']['status']}): \"{f['quote'][:110]}\"")
    for f in r["flagged"]:
        print(f"  dropped: {f['playbook_issue']} ({f['grounding']['status']})")
    for x in r["redlines"]:
        print(f"  redline {x['playbook_issue']}: {x['revised'][:140]}")
    if r["email"]:
        print(f"  email: {r['email']['subject']} ({len(r['email']['body'].split())} words)")
    if args.record and not (str(r["status"]).startswith("completed") and r["findings"] and r["email"]):
        # The app replays this file: never overwrite a good recording with a failed or empty run
        raise SystemExit(f"Not saving: a recording needs a completed run with findings and an email (status: {r['status']}).")
    if args.record:
        import datetime
        from modules.llm_engine import groq_model
        r["recorded"] = {"date": datetime.date.today().isoformat(), "model": groq_model(),
                         "side_label": ctx.playbook["sides"][ctx.side], "search": ctx.search_mode,
                         "human_review": "auto-approved every grounded finding"}
    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        with open(args.save, "w") as fh:
            json.dump(r, fh, indent=2, default=str)
        print(f"Saved {args.save}")


if __name__ == "__main__":
    main()
