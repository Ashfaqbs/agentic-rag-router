import json
import logging
from typing import Literal

from pydantic import BaseModel, field_validator

from app.groq_client import chat_completion
from app.mcp_client import call_tool
from app.rag_service import RetrievedChunk, search

logger = logging.getLogger(__name__)

_CLASSIFIER_SYSTEM_PROMPT = """You are a routing classifier. Given a user question, decide how it \
should be answered and respond with ONLY a JSON object matching this schema:
{"route": "RAG" | "TOOL" | "BOTH", "tool_name": string | null, "tool_arguments": object}

Available tools:
- get_current_datetime: no arguments
- calculate: {"expression": string} — basic arithmetic
- lookup_candidate_status: {"name": string} — mock candidate/BGV status lookup by name

Use "RAG" for questions about document content (policies, guidelines, forms, relocation, \
benefits, background verification process described in documents).
Use "TOOL" for questions that need a tool (date/time, arithmetic, candidate status lookup).
Use "BOTH" if the question needs both document context and a tool result.
Respond with ONLY the JSON object, no other text."""


class Classification(BaseModel):
    route: Literal["RAG", "TOOL", "BOTH"]
    tool_name: str | None = None
    tool_arguments: dict = {}

    @field_validator("tool_arguments", mode="before")
    @classmethod
    def _default_null_arguments(cls, value: dict | None) -> dict:
        return value if value is not None else {}


class AnswerTrace(BaseModel):
    """Full record of one orchestration run, for UI/debug visibility into routing."""

    question: str
    classification: Classification
    rag_chunks: list[RetrievedChunk] = []
    tool_result: str | None = None
    answer: str


def _classify(question: str) -> Classification:
    raw = chat_completion(_CLASSIFIER_SYSTEM_PROMPT, question)
    return Classification.model_validate_json(raw)


def _format_rag_context(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "No relevant documents found."
    return "\n\n".join(f"[{c.source_file}]: {c.text}" for c in chunks)


async def answer_question_with_trace(question: str) -> AnswerTrace:
    classification = _classify(question)
    logger.info("Classified question as %s", classification.route)

    rag_chunks: list[RetrievedChunk] = []
    tool_result: str | None = None
    context_parts: list[str] = []

    if classification.route in ("RAG", "BOTH"):
        rag_chunks = search(question, top_k=5)
        context_parts.append(f"Document context:\n{_format_rag_context(rag_chunks)}")
    if classification.route in ("TOOL", "BOTH"):
        tool_result = (
            await call_tool(classification.tool_name, classification.tool_arguments)
            if classification.tool_name
            else "No tool specified."
        )
        context_parts.append(f"Tool result:\n{tool_result}")

    synthesis_prompt = (
        f"Question: {question}\n\n"
        + "\n\n".join(context_parts)
        + "\n\nAnswer the question using only the information above. "
        "If it's document-derived, mention the source filename."
    )
    answer = chat_completion(
        "You are a helpful assistant. Answer concisely using only the provided context.",
        synthesis_prompt,
    )
    return AnswerTrace(
        question=question,
        classification=classification,
        rag_chunks=rag_chunks,
        tool_result=tool_result,
        answer=answer,
    )


async def answer_question(question: str) -> str:
    trace = await answer_question_with_trace(question)
    return trace.answer
