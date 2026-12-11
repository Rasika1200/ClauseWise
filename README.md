# ClauseWise

**Upload a contract, get a risk review, ask it questions in plain English, and let an agent negotiate it for your side.**
A retrieval-augmented (RAG) contract analysis app with a LangGraph negotiation agent and an MCP server, evaluated on the CUAD legal benchmark.

[**▶ Try the live demo**](https://clausewise-rasika.streamlit.app) · [Evaluation results](evaluation/EVALUATION_RESULTS.md) · [Agent evaluation](evaluation/AGENT_EVALUATION.md) · [Architecture](docs/ARCHITECTURE.md)

[![Tests](https://github.com/Rasika1200/ClauseWise/actions/workflows/tests.yml/badge.svg)](https://github.com/Rasika1200/ClauseWise/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

> The demo runs on Streamlit Community Cloud's free tier. If it has been idle it shows a "wake up" screen; click it and give it a minute.
> Click **✨ Load Demo Contract** to explore a real AMD–OpenAI agreement without uploading anything.

![Contract review: overall risk, suggested routing, plain-English summary and key-terms checklist](docs/screenshots/review.png)

**Stack:** Python · Streamlit · LangGraph · MCP (Python SDK) · Groq (`gpt-oss-20b`, Whisper) · ChromaDB · BM25 · sentence-transformers (MiniLM, cross-encoder) · FastAPI · SQLite · Plotly

---

## What it does

- **Negotiation Agent.** Pick a side (buyer, vendor, cardholder, employee…); a LangGraph agent searches the contract, records the terms that hurt that side against a negotiation playbook, pauses for you to approve, edit or reject each finding, then drafts clause redlines and a negotiation email. Every quote is checked against the contract before you see it. One-click demo and a recorded replay included.
- **MCP server.** The agent's contract tools, playbooks and review prompt over the Model Context Protocol, so Claude Desktop, Claude Code or any MCP client can run the same guarded review ([mcp_server/](mcp_server/README.md)).
- **Contract review.** Extracts the key clauses with verbatim quotes, rates each one's risk, writes a plain-English summary and suggests which team should review it (Legal, Finance…).
- **Key-terms checklist by document type.** Detects the type (NDA, employment, lease, loan, credit card or commercial contract) and fills a checklist for that type, with a favorability score and the quoted evidence behind each term.
- **Q&A with citations.** Answers questions using only the contract text, shows the source passages, and says "the document does not specify" rather than guessing.
- **Voice questions.** Record a question in the browser; Groq-hosted Whisper transcribes it.
- **Human-in-the-loop validation.** Accept, edit or reject each extracted clause; decisions are logged to SQLite as an audit trail.
- **Risk dashboard and reports.** Risk meter and clause-level breakdown, a downloadable Word report, and print-to-PDF.
- **Compare documents.** Put two agreements of the same kind side by side (two leases, two credit cards…) and see which is better on each term, and why.
- **Chrome extension** *(local only)*. A sidebar that sends the current web page to a FastAPI backend for analysis.

| Q&A with source matching | Risk dashboard |
| :---: | :---: |
| ![Q&A answer with source match and legal citations](docs/screenshots/qa.png) | ![Risk dashboard with overall profile, score and risk meter](docs/screenshots/dashboard.png) |

## How it works

```mermaid
graph TD
    A[PDF / DOCX / web page] --> B[Semantic chunking]
    B --> C[Clause matcher<br/>MiniLM similarity]
    B --> D[(ChromaDB + BM25)]
    Q[Question] --> E[Hybrid retrieval<br/>RRF fusion]
    D --> E
    E --> F[Cross-encoder re-rank]
    F --> G[Groq gpt-oss-20b]
    C --> G
    G --> H[Streamlit UI / Chrome extension]
    H --> I[(SQLite audit log)]
```

1. **Ingest:** PyMuPDF / python-docx extract text; sentences are embedded and split where topic similarity drops (semantic chunking).
2. **Classify:** each chunk is matched to a 13-type clause taxonomy by embedding similarity, giving clause labels and risk weights without an LLM call.
3. **Retrieve:** questions run against dense (MiniLM) and sparse (BM25) search, fused with Reciprocal Rank Fusion, then re-ranked by a cross-encoder. Optional HyDE and query expansion.
4. **Generate:** Groq `gpt-oss-20b` (temperature 0) produces the review and answers from the retrieved context only, with JSON-structured output validated by Pydantic.
5. **Fallbacks:** if Groq is unavailable, a local Ollama model is tried, then a deterministic keyword engine, so the app degrades instead of failing.

More detail in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Negotiation Agent

```mermaid
graph LR
    P[Planner LLM] -->|tool call| T[Review tools<br/>search · key terms · playbook · record_finding]
    T -->|result| P
    P -->|done or limit hit| G[Grounding check]
    G --> H{{Human review<br/>approve · edit · reject}}
    H --> D[Drafter LLM]
    D -->|tool call| R[draft_redline · draft_email]
    R --> D
    D --> F[Finalize + SQLite log]
```

- **Graph:** LangGraph `StateGraph` with a checkpointer; the human review step is an `interrupt()` that the UI resumes with the reviewer's decisions. Tool calls stream to the page as a live trace.
- **Tools:** 7 JSON-schema tools called by `gpt-oss-20b` (one per turn). Search is hybrid RAG over the uploaded contract, or keyword search for the demo.
- **Guardrails:** `record_finding` rejects any quote that isn't in the contract (verbatim or near-verbatim) and shows the agent the closest real sentences; it also refuses clauses that only restrict the other party, since the agent knows which names stand for its side (e.g. "Customer" vs "Manufacturer").
- **Limits:** 12 review steps, 6 drafting steps, a 22K / 32K token budget and 240 s per run, sized for Groq's free tier. Malformed tool calls that Groq rejects are repaired from the rejected output.
- **Audit:** every run, finding and human decision is logged to SQLite.

**Agent evaluation** (20 fixed scenarios: 17 CUAD contracts negotiated for the buyer or vendor, 3 CFPB credit card agreements for the cardholder; December 2026):

| Metric | Result |
| :--- | :--- |
| Precision of issues found | **0.96** (24 / 25) |
| Recall of expected issues | **0.33** (24 / 72) |
| Ungrounded quotes that reached human review | **0** (2 of 27 rejected by the guardrail) |
| Valid tool calls | **99.2%** (252 / 254) |
| Runs completed | 19 / 20 |
| Tokens / wall-clock per run (median) | 26.6K / 156 s |

The agent is precise but not thorough: 16 of 20 reviews hit the token or step limit before checking every playbook issue, so issues late in the playbook (non-compete, exclusivity) are often missed. Failure analysis and reproduction: [AGENT_EVALUATION.md](evaluation/AGENT_EVALUATION.md).

## Evaluation

Measured on **CUAD v1** (510 commercial contracts annotated by lawyers) with `gpt-oss-20b`, November 2026, using the app's own code paths:

| Metric | Result | Sample |
| :--- | :--- | :--- |
| Clause-type detection F1 (micro, 6 CUAD-scorable types) | **0.71** (P 0.69 / R 0.74) | 510 contracts |
| Extracted clause quotes found verbatim in the contract | **82%** (4% invented) | 122 clauses |
| Q&A accuracy on "does the contract cover X?" | **85%** | 60 questions |
| Q&A false "clause exists" claims | **13%** | 30 questions |
| Retrieval: gold passage in top-8 context | **93%** | 30 questions |
| Median Groq latency | **~1.2 s** | |

**What the evaluation found**
- Governing law (F1 0.94), liability caps (0.79) and IP (0.77) are detected reliably; non-compete (0.44) is the weakest type.
- Retrieval finds the right passage 93% of the time; most Q&A misses happen *after* retrieval, when the strict "don't guess" prompt makes the model too cautious.
- All invented quotes came from one very long contract whose first pages are a table of contents, which shows that the extraction step needs better chunk selection on long documents.

Per-type results, failure analysis, limitations and reproduction steps: [EVALUATION_RESULTS.md](evaluation/EVALUATION_RESULTS.md). Reproduce with `python evaluation/run_eval.py`.

## Run it locally

```bash
git clone https://github.com/Rasika1200/ClauseWise.git
cd ClauseWise
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then add your free Groq key: https://console.groq.com/keys
streamlit run app/main_app.py
```

- **macOS:** neural models (MiniLM embeddings, cross-encoder) are off by default because of PyTorch thread deadlocks; run with `CLAUSEWISE_NEURAL=1 streamlit run app/main_app.py` to enable them. Without them the app uses TF-IDF embeddings.
- **Chrome extension:** start the API with `uvicorn api.main:app --reload`, then load `extension/` as an unpacked extension in `chrome://extensions`.
- **Tests:** `pytest`
- **MCP server:** `python mcp_server/clausewise_mcp.py` exposes the Negotiation Agent's contract tools to any MCP client (Claude Desktop, Claude Code, IDEs). See [mcp_server/README.md](mcp_server/README.md).

## Project structure

```text
app/            Streamlit app (main_app.py) + slim requirements for Streamlit Cloud
modules/        Pipeline: doc_processor, embedder, clause_matcher, rag_pipeline,
                llm_engine, doc_types, db_manager, voice_handler, telemetry,
                negotiation_agent (LangGraph graph), agent_tools, grounding
api/            FastAPI backend for the Chrome extension
extension/      Chrome sidebar extension
mcp_server/     MCP server: the agent's contract tools, playbook resource and review prompt
evaluation/     CUAD evaluation, Negotiation Agent evaluation (20 scenarios), results
tests/          pytest unit tests (run in GitHub Actions)
notebooks/      Exploration and demo notebooks
data/           Demo contracts, negotiation playbooks (data/playbooks/)
docs/           Architecture notes and screenshots
```

## What's next

- Select the chunks sent for extraction by clause relevance instead of taking the first 8, to stop the invented-clause failure on long contracts.
- Improve the non-compete and assignment descriptions in the clause matcher (lowest recall in the evaluation).
- Loosen the Q&A prompt where the right passage was retrieved but the model still declined to answer.
- Run a small user study to measure the human-in-the-loop acceptance rate.

> **Disclaimer:** ClauseWise is a portfolio project and a technical analysis tool, not a lawyer. Its output is not legal advice.

---

Built by **Rasika Shrikant Nilatkar** as the DATS 6501 Capstone at The George Washington University.
