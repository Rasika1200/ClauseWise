# ClauseWise Technical Architecture

## 1. System Overview
ClauseWise is a multi-tier application designed for high-speed legal document analysis. It utilizes a **Decoupled RAG (Retrieval-Augmented Generation)** architecture.

## 2. Core Components

### 2.1 Document Processing (`modules/doc_processor.py`)
- **Extraction:** Uses PyMuPDF and Python-Docx to handle unstructured data.
- **Chunking:** Implements a sliding-window algorithm (500-word window, 80-word overlap) to preserve semantic context at sentence boundaries.

### 2.2 Embedding & Retrieval (`modules/embedder.py`, `modules/rag_pipeline.py`)
- **Model:** `all-MiniLM-L6-v2` (384-dimensional dense vectors).
- **Vector Store:** ChromaDB with Cosine Similarity indexing.
- **RAG Pipeline:** Performs semantic search, context assembly, and metadata-aware retrieval.

### 2.3 AI Engine (`modules/llm_engine.py`)
- **Primary:** Groq Cloud (`openai/gpt-oss-20b`, low reasoning effort), ~1.2 s median latency.
- **Resiliency:** Automated fallback to local Ollama (Llama 3.2 3B) during network failure or rate-limiting.
- **Guardrails:** Deterministic prompting (Temperature = 0.0) with strict source-grounding instructions.

### 2.4 User Interfaces
- **Streamlit (`app/main_app.py`):** The primary analytical workspace featuring glassmorphism UI and Plotly risk gauges.
- **Chrome Extension (`extension/`):** A frontend overlay that connects to the FastAPI backend (`api/main.py`) for on-the-fly webpage analysis.

### 2.5 Negotiation Agent (`modules/negotiation_agent.py`, `modules/agent_tools.py`, `app/agent_page.py`)
Reviews a contract for one side of a negotiation using a playbook (`data/playbooks/*.json`: issues, standard /
acceptable / red-flag positions, red-flag patterns and the names each side goes by).

- **Graph (LangGraph `StateGraph`):** `planner` ⇄ `review_tools` → `ground` → `human_review` → `drafter` ⇄
  `draft_tools` → `finalize`. Conditional edges skip to `finalize` when there is nothing to review or a run fails.
- **Human in the loop:** `human_review` calls `interrupt()`; the Streamlit page shows the findings and resumes the
  graph with `Command(resume=decisions)` (approve / edit severity and explanation / reject). State is checkpointed
  with `InMemorySaver`; per-run objects (`AgentContext`: contract text, chunks, playbook, findings) travel in
  `config["configurable"]` so they are not checkpointed.
- **Tools:** review: `search_contract` (hybrid RAG over the contract, or BM25 for the demo; passages are tagged
  with the playbook red flags they match), `get_key_terms`, `compare_to_playbook` (rule-based), `record_finding`,
  `finish_review`; drafting: `draft_redline`, `draft_email`, `finish`. Exposed as JSON-schema function tools,
  one call per turn, temperature 0.
- **Guardrails:** `record_finding` accepts a quote only if it is verbatim or near-verbatim in the contract
  (`modules/grounding.py`), returning the closest real sentences otherwise; it refuses clauses marked as
  restricting only the other party; `ground` re-checks every finding before review; redlines must start from
  the contract's own wording; repeated identical calls are refused after one retry.
- **Limits:** 12 review steps, 6 drafting steps, 22K review / 32K total tokens and 240 s of node time per run.
  Tokens are metered with a `ContextVar` that follows the LLM calls into graph nodes.
- **Reliability:** when Groq rejects a turn with `tool_use_failed` (malformed tool-call JSON), the tool name and
  arguments are repaired from the rejected output, falling back to resampling; rate limits are retried.
- **Output and audit:** findings, redlines, email and the full trace are shown live and downloadable; runs and
  human decisions are stored in SQLite (`agent_runs`, HITL decisions).
- **Evaluation:** `evaluation/agent_eval.py` runs the same graph on 20 fixed scenarios and scores issue
  precision/recall, quote grounding, evidence match, tool use and cost
  ([AGENT_EVALUATION.md](../evaluation/AGENT_EVALUATION.md)).

### 2.6 MCP server (`mcp_server/clausewise_mcp.py`)
The agent's contract tools over the Model Context Protocol (official Python SDK, `MCPServer`, stdio), so an
external MCP client's model can run the review: 9 typed and annotated tools (`open_contract`, `search_contract`,
`compare_to_playbook`, `get_key_terms`, `record_finding`, `list_findings`, `draft_redline`, `draft_email`,
`list_playbooks`), a `clausewise://playbooks/{doc_type}` resource and a `review_contract` prompt. It reuses
`modules/agent_tools.py`, so the grounding and party-awareness guardrails apply unchanged.

## 3. Data Flow
1. **User Uploads** contract -> **Processor** chunks text.
2. **Embedder** generates vectors -> **ChromaDB** stores index.
3. **User Asks Question** -> **Pipeline** retrieves relevant chunks.
4. **LLM Engine** generates grounded answer -> **UI** displays response with citations.
5. **Human Reviewer** validates finding -> **SQLite** stores decision for audit.
6. **Negotiation Agent:** user picks a side -> **planner** searches and records findings (grounding-checked) ->
   **human reviewer** approves / edits / rejects -> **drafter** writes redlines and an email -> **SQLite** logs the run.
