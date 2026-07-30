import json
from unittest.mock import AsyncMock, patch

import pytest

from app.orchestrator import Classification, answer_question


@pytest.mark.asyncio
@patch("app.orchestrator.chat_completion")
@patch("app.orchestrator.search")
async def test_answer_question_routes_to_rag(mock_search, mock_chat):
    mock_chat.side_effect = [
        json.dumps({"route": "RAG", "tool_name": None, "tool_arguments": {}}),
        "Based on the docs, the answer is X.",
    ]
    mock_search.return_value = []

    result = await answer_question("What is the relocation policy?")

    assert result == "Based on the docs, the answer is X."
    assert mock_chat.call_count == 2


@pytest.mark.asyncio
@patch("app.orchestrator.call_tool", new_callable=AsyncMock)
@patch("app.orchestrator.chat_completion")
async def test_answer_question_routes_to_tool(mock_chat, mock_call_tool):
    mock_chat.side_effect = [
        json.dumps(
            {
                "route": "TOOL",
                "tool_name": "calculate",
                "tool_arguments": {"expression": "2+2"},
            }
        ),
        "The result is 4.",
    ]
    mock_call_tool.return_value = "4"

    result = await answer_question("What is 2+2?")

    assert result == "The result is 4."
    mock_call_tool.assert_awaited_once_with("calculate", {"expression": "2+2"})


def test_classification_parses_valid_json():
    raw = json.dumps({"route": "BOTH", "tool_name": "get_current_datetime", "tool_arguments": {}})
    parsed = Classification.model_validate_json(raw)
    assert parsed.route == "BOTH"
    assert parsed.tool_name == "get_current_datetime"
