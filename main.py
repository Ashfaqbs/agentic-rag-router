import asyncio
import logging
import sys

from app.orchestrator import answer_question

logging.basicConfig(level=logging.WARNING)

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


async def chat_loop() -> None:
    print("RAG + MCP Orchestrator — ask a question (type 'exit' to quit)\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue
        try:
            answer = await answer_question(question)
            print(f"\nAssistant: {answer}\n")
        except RuntimeError as exc:
            print(f"\n[Error] {exc}\n")


if __name__ == "__main__":
    asyncio.run(chat_loop())
