# Architecture: RAG + MCP Orchestrator/Classifier

This document explains the routing pattern this project implements, why it's
built the way it is, and where the same idea shows up elsewhere. For setup and
run instructions, see [README.md](README.md).

## The concept

An LLM app answering questions usually needs more than one source of truth:

- **Document knowledge** — policies, manuals, PDFs. Answered by embedding the
  question, searching a vector database for relevant chunks, and grounding the
  LLM's answer in them. This is **RAG** (Retrieval-Augmented Generation).
- **Live/tool knowledge** — a calculation, the current time, a database lookup,
  an API call. Answered by calling a function and using its result. This is
  **tool use** (exposed here via **MCP**, the Model Context Protocol).

Sending every question through both wastes tokens and can pollute the answer
with irrelevant context. Hardcoding keyword rules to pick a path is brittle —
natural language doesn't sort itself into `if/elif` buckets.

The fix, used broadly across the industry under names like **semantic
routing**, **router query engine** (LlamaIndex), or **router chain**
(LangChain), is a small, fast decision step *before* either path runs: an LLM
call reads the question and picks a route. That's what `app/orchestrator.py`
does — one Groq call classifies each question as `RAG`, `TOOL`, or `BOTH`
before anything else happens.

This project deliberately uses **single-step routing** (classify once, run
the chosen path once, synthesize) rather than a full agentic loop (reason →
act → observe → repeat, as in ReAct-style agents). That's a legitimate
simplicity/debuggability trade-off for a small, fixed set of tools and one
document collection — see the in-app **Architecture** tab in the Streamlit UI
(`streamlit run app/streamlit_app.py`) for a live version of this diagram plus
links to further reading on where single-step routing stops being enough
(many tools, ambiguous queries, answers that depend on a prior tool's
result).

## Diagram

```mermaid
flowchart TD
    U[User question] --> C["Classifier (Groq LLM call)<br/>returns route, tool_name, tool_arguments"]
    C -->|route = RAG or BOTH| R["RAG path<br/>embed query -> Weaviate search -> top-k chunks"]
    C -->|route = TOOL or BOTH| T["TOOL path<br/>MCP tool call<br/>(calculate / datetime / candidate lookup)"]
    R --> S["Synthesis (Groq LLM call)<br/>combines context into final answer"]
    T --> S
    S --> A[Answer to user]
```

## Where this pattern shows up in production systems

- **Customer support assistants** — route "how do I reset my password"
  (docs/FAQ, RAG) vs. "what's the status of my ticket #4521" (live API call,
  tool).
- **Enterprise search/copilots** — route between multiple knowledge bases
  (HR docs, engineering wiki, ticketing system) and structured data lookups
  (SQL, CRM).
- **Coding assistants** — route between "explain this API" (docs RAG) and
  "run this code / check this build" (tool execution).
- **LLM API tool-calling** — OpenAI's and Anthropic's native tool-calling
  APIs are the same mechanism at the model level: the model is given a set
  of callable tools plus (implicitly) the option to just answer from its own
  knowledge, and it decides per-turn which to use. This project's classifier
  step does that decision explicitly and separately instead of relying on
  the model's built-in tool-choice behavior, which keeps the routing logic
  visible and independently testable (see `tests/test_orchestrator.py`).

## Key design decisions

- Embeddings are computed locally (`sentence-transformers`), not via a
  Weaviate module — keeps Docker to one container and embedding logic
  visible in Python instead of hidden behind a Weaviate plugin.
- Ingestion is a manual one-time script, not automatic on startup — keeps
  startup fast and re-ingestion an intentional, visible action.
- The classifier is a dedicated Groq call returning structured JSON
  (`RAG`/`TOOL`/`BOTH`), not a full agentic tool-calling loop — simpler to
  read, test, and debug than a ReAct-style loop.
- `mcp_client.py` dispatches to MCP tool functions in-process rather than
  through `fastmcp.Client`, because the pinned `fastmcp==0.4.1` (needed for
  its `@mcp.tool()` decorator to keep functions plain-callable) has no
  `Client` class in that version.
- Weaviate is mapped to host port 8081, not the default 8080, to avoid
  clashing with unrelated local services. `app/config.py` exposes
  `weaviate_host`/`weaviate_port` parsed from `WEAVIATE_URL`, used via
  `weaviate.connect_to_custom()`.

## Further reading

- [Weaviate — What Is Agentic RAG?](https://weaviate.io/blog/what-is-agentic-rag)
- [Neo4j — Agentic RAG: what it is, how it works, when to use it](https://neo4j.com/blog/agentic-ai/what-is-agentic-rag/)
- [Agentic RAG With LlamaIndex — Router Query Engine (Medium)](https://medium.com/aimonks/agentic-rag-with-llama-index-router-query-engine-01-381e83a418af)
- [RAG Routers: Semantic Routing with LLMs and Tool Calling (Medium)](https://medium.com/@giacomo__95/rag-routers-semantic-routing-with-llms-and-tool-calling-b53dd8fae7fa)
- [AIMultiple — Top 20+ Agentic RAG Frameworks](https://aimultiple.com/agentic-rag)
