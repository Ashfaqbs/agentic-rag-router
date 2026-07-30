# RAG + MCP Orchestrator/Classifier

CLI app (with a Streamlit UI) that answers questions by routing them to a RAG
pipeline (PDF Q&A via Weaviate) or an MCP tool server (FastMCP), classified by
a Groq LLM call.

For the concept behind the routing, an architecture diagram, and design
rationale, see **[ARCHITECTURE.md](ARCHITECTURE.md)**.

## Tech Stack

Python 3.12, Weaviate (Docker), sentence-transformers, FastMCP, Groq API,
Streamlit.

## How to Run

1. `docker compose up -d` — starts Weaviate on localhost:8081 (host port; container listens on 8080)
2. Copy `.env.example` to `.env` and fill in `GROQ_API_KEY` and `PDF_SOURCE_DIR`
3. `pip install -r requirements.txt`
4. `python -m app.ingest` — one-time: embeds PDFs from `PDF_SOURCE_DIR` into Weaviate
5. Run it either way:
   - `python main.py` — CLI chat loop
   - `streamlit run app/streamlit_app.py` — UI with a Chat tab (live
     classification + retrieved chunks per question), an Ingested Documents
     tab (inspect what's in Weaviate, including raw embedding vectors), a
     Tools tab (test MCP tools directly), and an Architecture tab (the
     routing pattern explained in-app)

## Testing

```
python -m pytest -q
```

16 tests, all mocking Groq/Weaviate/MCP calls — no live network access
required to run the suite.

## Project Structure

- `app/config.py` — typed settings loaded from `.env`
- `app/ingest.py` — one-time PDF ingestion script
- `app/rag_service.py` — Weaviate search + document/chunk inspection helpers
- `app/mcp_server.py` — FastMCP demo tools
- `app/mcp_client.py` — MCP client wrapper (in-process dispatch, see [ARCHITECTURE.md](ARCHITECTURE.md))
- `app/groq_client.py` — Groq chat completion wrapper
- `app/orchestrator.py` — classify + route + synthesize
- `app/streamlit_app.py` — UI: Chat / Ingested Documents / Tools / Architecture
- `main.py` — CLI entry point
- `tests/` — pytest suite, mirrors `app/` module names
- `outputs/` — saved run transcripts
- `ARCHITECTURE.md` — concept, diagram, design decisions, further reading
