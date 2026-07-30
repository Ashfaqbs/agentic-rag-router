import pytest

from app.mcp_client import call_tool


@pytest.mark.asyncio
async def test_call_tool_returns_string_result():
    result = await call_tool("get_current_datetime", {})
    assert isinstance(result, str)
    assert "T" in result


@pytest.mark.asyncio
async def test_call_tool_passes_arguments():
    result = await call_tool("calculate", {"expression": "3 * 3"})
    assert result == "9"


@pytest.mark.asyncio
async def test_call_tool_unknown_tool_returns_error_string():
    result = await call_tool("does_not_exist", {})
    assert "error" in result.lower()
