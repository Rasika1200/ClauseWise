# Negotiation Agent evaluation

How well does the Contract Negotiation Agent find the negotiation issues a contract actually contains, back
them with real quotes, and use its tools correctly? This page reports measured numbers only; the tables are
generated from the cached runs in [`agent_eval_runs/`](agent_eval_runs/) by
[`agent_eval.py`](agent_eval.py).

## Setup

- **Agent:** the same LangGraph graph the app runs ([`modules/negotiation_agent.py`](../modules/negotiation_agent.py)),
  Groq `openai/gpt-oss-20b` (reasoning effort low), default limits: 12 review steps, 6 drafting steps,
  22K review / 32K total token budget, 240 s of node time.
- **Search:** keyword search over the contract's chunks (`search_mode="bm25"`, as in the app's demo button),
  so runs don't depend on the vector index or which embedding model a machine has.
- **Human review:** auto-approves every grounded finding. Precision is therefore measured *before* any
  human filtering; in the app a reviewer would reject some findings.
- **Scenarios (20, fixed):**
  - 17 CUAD v1 commercial contracts (supply, services, outsourcing, distribution, licence, consulting;
    at most 30K characters), 9 negotiated for the buyer and 8 for the vendor. Picked deterministically
    (sha1 order of title and side), one side per contract. The demo contract (Agape supply agreement) is
    excluded because the prompts were tuned on it.
  - 3 CFPB credit card agreements (Disney Visa/Chase, BJ's and Bass Pro/Capital One), for the cardholder.

## Ground truth

- **CUAD:** a playbook issue is *expected* when the contract has a CUAD annotation for one of the issue's
  CUAD categories (listed in [`data/playbooks/commercial.json`](../data/playbooks/commercial.json)) and the
  issue applies to the scenario's side. Example: `liability_cap` is expected for the buyer when CUAD marks a
  *Cap On Liability* clause.
- **Cards:** labels written from the agreement text, each with a verbatim evidence quote
  ([`agent_eval_card_labels.json`](agent_eval_card_labels.json)); a test checks every quote against the PDF.

CUAD marks whether a clause type is *present*, not whether it is bad for one side. The playbook treats each
of these clause types as a negotiation point for the side it lists, so presence is a reasonable proxy, but
not a perfect one: a present clause can already be acceptable, and then the agent is right to skip it.
The agent also skips, by design, a clause that only restricts the *other* party (for example exclusivity
granted to the buyer protects the buyer): it is told which party names stand for its side, and
`record_finding` refuses a finding marked as restricting only the other side. CUAD presence still counts
such a clause as expected, so recall against it is a lower bound.

## Metrics

- **Precision / recall** of playbook issues per run (micro-averaged; an issue counts once per run).
- **Quote grounding:** share of `record_finding` attempts whose quote passed the verbatim check; and the
  number of ungrounded findings that reached human review (the guardrail should make this 0).
- **Evidence match:** share of correct findings whose quote overlaps the CUAD-annotated span (or the card
  label's evidence) by at least 60% of words.
- **Tool use:** valid tool calls (known tool, valid arguments, not a refused repeat), plus four per-run
  tool-selection checks: searched before its first finding; recorded something when issues exist; the
  drafter (not the finalize fallback) redlined every approved finding; the drafter wrote the email.
- **Repaired tool calls:** gpt-oss-20b sometimes writes a tool call with a broken trailing argument and
  Groq rejects the turn (`tool_use_failed`). The agent repairs the call from the rejected output when the
  tool name and arguments are intact (otherwise it resamples); the report counts how often this happened.
- **Reliability and cost:** failed runs, which limit stopped the review, LLM decisions, tokens and
  wall-clock time per run. Runs cut off by Groq's rate limit or daily quota are not cached and are rerun.

## Results

<!-- RESULTS:START -->
_No runs yet._
<!-- RESULTS:END -->

## Failure analysis

Written once all 20 runs are in (the eval runs in batches across days because of Groq's free-tier quota).

## Reproduce

```bash
python evaluation/agent_eval.py --list                          # scenarios and which are done
python evaluation/agent_eval.py --run 6 --max-tokens 120000     # one batch (needs GROQ_API_KEY and CUAD data)
python evaluation/agent_eval.py --report                         # regenerate the tables above
```

CUAD v1 (The Atticus Project) is licensed CC BY 4.0. The playbooks are illustrative samples written for
ClauseWise, not legal advice.
