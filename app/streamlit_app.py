import asyncio
import sys
from pathlib import Path

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from app.mcp_server import calculate, get_current_datetime, lookup_candidate_status
from app.orchestrator import _CLASSIFIER_SYSTEM_PROMPT, answer_question_with_trace
from app.rag_service import fetch_document_chunks, list_ingested_documents

st.set_page_config(page_title="RAG + MCP Orchestrator", layout="wide")

if "history" not in st.session_state:
    st.session_state.history = []

chat_tab, docs_tab, tools_tab, architecture_tab = st.tabs(
    ["Chat", "Ingested Documents", "Tools", "Architecture"]
)


with chat_tab:
    st.subheader("Ask a question")
    st.caption(
        "Every question is classified by a Groq LLM call into RAG, TOOL, or BOTH "
        "before being answered. The classifier's raw decision is shown below each answer."
    )
    with st.expander("Classifier system prompt (what the LLM is told)"):
        st.code(_CLASSIFIER_SYSTEM_PROMPT, language="text")

    question = st.text_input("Question", key="question_input")
    ask_clicked = st.button("Ask", type="primary")

    if ask_clicked and question.strip():
        with st.spinner("Classifying, retrieving, and synthesizing..."):
            trace = asyncio.run(answer_question_with_trace(question.strip()))
        st.session_state.history.insert(0, trace)

    for trace in st.session_state.history:
        st.markdown(f"**You:** {trace.question}")
        st.markdown(f"**Assistant:** {trace.answer}")

        route_color = {"RAG": "blue", "TOOL": "orange", "BOTH": "violet"}[
            trace.classification.route
        ]
        st.markdown(f":{route_color}[Route: {trace.classification.route}]")

        with st.expander("Classification + routing detail"):
            st.json(trace.classification.model_dump())

            if trace.rag_chunks:
                st.markdown("**Retrieved document chunks:**")
                st.dataframe(
                    [
                        {
                            "source_file": c.source_file,
                            "distance": round(c.score, 4),
                            "text_preview": c.text[:200],
                        }
                        for c in trace.rag_chunks
                    ],
                    use_container_width=True,
                )

            if trace.tool_result is not None:
                st.markdown("**Tool result:**")
                st.code(trace.tool_result, language="text")
        st.divider()


with docs_tab:
    st.subheader("Documents ingested into Weaviate")
    st.caption("Reflects the `Document` collection as currently stored — run `python -m app.ingest` to refresh.")

    if st.button("Refresh"):
        st.cache_data.clear()

    @st.cache_data(ttl=30)
    def _load_documents():
        return list_ingested_documents()

    try:
        documents = _load_documents()
    except Exception as exc:
        st.error(f"Could not reach Weaviate: {exc}")
        documents = []

    if documents:
        st.dataframe(
            [{"source_file": d.source_file, "chunk_count": d.chunk_count} for d in documents],
            use_container_width=True,
        )
        st.caption(f"Total: {len(documents)} documents, {sum(d.chunk_count for d in documents)} chunks.")

        selected_file = st.selectbox(
            "Preview chunks + vectors for a document", [d.source_file for d in documents]
        )
        if selected_file:
            chunks = fetch_document_chunks(selected_file)
            for chunk in chunks:
                with st.expander(f"Chunk {chunk.chunk_index} ({chunk.vector_dims} dims)"):
                    st.text(chunk.text)
                    st.caption(f"Vector preview (first {len(chunk.vector_preview)} of {chunk.vector_dims} dims):")
                    st.code(chunk.vector_preview, language="python")
    else:
        st.info("No documents found. Run `python -m app.ingest` after starting Weaviate.")


with tools_tab:
    st.subheader("MCP tools (direct test, bypasses classifier)")
    st.caption("These call the same functions the orchestrator's classifier routes TOOL/BOTH questions to.")

    st.markdown("#### get_current_datetime")
    if st.button("Call get_current_datetime()"):
        st.code(get_current_datetime())

    st.markdown("#### calculate")
    expression = st.text_input("Expression", value="2 + 2 * 3")
    if st.button("Call calculate()"):
        st.code(calculate(expression))

    st.markdown("#### lookup_candidate_status")
    name = st.text_input("Candidate name", value="Jane Doe")
    if st.button("Call lookup_candidate_status()"):
        st.code(lookup_candidate_status(name))


with architecture_tab:
    st.subheader("How the routing actually works")
    st.caption(
        "This is a general architecture pattern, not something specific to this "
        "project — the same idea shows up under names like 'RAG router', "
        "'semantic routing', 'router query engine', and 'agentic RAG'."
    )

    st.markdown(
        """
### The core problem this pattern solves

An LLM app that answers questions usually needs more than one source of truth:
some questions are answered by **documents** (policies, manuals, PDFs — a RAG
pipeline), others need a **live action** (a calculation, an API call, a
database lookup — a tool call). Sending every question through both is
wasteful and can confuse the answer with irrelevant context. Picking one path
with hardcoded keyword rules is brittle — natural language doesn't sort
itself into `if/elif` buckets.

The fix used across the industry — LlamaIndex calls it a **Router Query
Engine**, LangChain calls it a **Router Chain**, most people just call it a
**semantic router** — is to insert a small, fast decision step *before*
either path runs: an LLM call (or a lightweight classifier) reads the
question and picks a route. This is the same idea whether the choice is
"which vector index?", "which document type?", or, as in this project,
"documents vs. tools".
"""
    )

    st.graphviz_chart(
        """
        digraph {
            rankdir=TB;
            node [shape=box, style="rounded,filled", fontname="Helvetica", fillcolor="#1e293b", fontcolor="white", color="#475569"];
            edge [color="#94a3b8", fontname="Helvetica", fontcolor="#cbd5e1"];

            user [label="User question", shape=ellipse, fillcolor="#0f172a"];
            classifier [label="Classifier\\n(Groq LLM call)\\nreturns {route, tool_name, tool_arguments}", fillcolor="#7c3aed"];
            rag [label="RAG path\\nembed query -> Weaviate\\nsearch -> top-k chunks"];
            tool [label="TOOL path\\nMCP tool call\\n(calculate / datetime / lookup)"];
            synth [label="Synthesis\\n(Groq LLM call)\\ncombines context -> final answer", fillcolor="#7c3aed"];
            answer [label="Answer to user", shape=ellipse, fillcolor="#0f172a"];

            user -> classifier;
            classifier -> rag [label="route = RAG or BOTH"];
            classifier -> tool [label="route = TOOL or BOTH"];
            rag -> synth;
            tool -> synth;
            synth -> answer;
        }
        """
    )

    st.markdown(
        """
### Where this project's version sits on the spectrum

Research on this pattern (see sources below) generally describes two tiers:

1. **Single-step routing** — one classification call picks a path, that path
   runs once, and the result is synthesized into an answer. No loop, no
   re-planning. This is what this project does: `orchestrator.py`'s
   `_classify()` makes exactly one Groq call, then `answer_question_with_trace()`
   runs the chosen path(s) exactly once.
2. **Multi-step / agentic loop (ReAct-style)** — the LLM reasons, takes an
   action (retrieve or call a tool), *observes* the result, and decides
   whether to act again, iterating until it's satisfied. This is what
   "agentic RAG" usually refers to: the model can retry retrieval with a
   reformulated query, chain multiple tool calls, or mix several retrievers
   (vector search, web search, SQL) per question.

This project deliberately uses **single-step routing**, not the full agentic
loop — documented in the design doc as a simplicity/debuggability trade-off.
It's the same trade-off the semantic-routing literature describes: route with
an LLM or small classifier, skip the iterative reasoning loop unless a query
actually needs it. For a demo with 3 tools and one document set, a second
pass essentially never has new information to act on, so the loop wouldn't
change outcomes here — the trade-off would tip the other way, and be worth
revisiting, in a system with many tools, ambiguous queries, or answers that
depend on the result of a prior tool call.

### Where this pattern shows up in production systems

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

### Further reading

- [Weaviate — What Is Agentic RAG?](https://weaviate.io/blog/what-is-agentic-rag)
- [Neo4j — Agentic RAG: what it is, how it works, when to use it](https://neo4j.com/blog/agentic-ai/what-is-agentic-rag/)
- [LlamaIndex-based Router Query Engine walkthrough (Medium)](https://medium.com/aimonks/agentic-rag-with-llama-index-router-query-engine-01-381e83a418af)
- [RAG Routers: Semantic Routing with LLMs and Tool Calling (Medium)](https://medium.com/@giacomo__95/rag-routers-semantic-routing-with-llms-and-tool-calling-b53dd8fae7fa)
- [AIMultiple — Top Agentic RAG Frameworks](https://aimultiple.com/agentic-rag)
"""
    )
