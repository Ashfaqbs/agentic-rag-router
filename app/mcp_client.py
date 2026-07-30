import logging

from app.mcp_server import calculate, get_current_datetime, lookup_candidate_status

logger = logging.getLogger(__name__)

# The installed fastmcp version (0.4.1, pinned in requirements.txt for
# mcp_server.py's @mcp.tool() decorator to keep tool functions plain-callable)
# does not expose a fastmcp.Client class. Dispatch in-process directly to the
# same tool functions mcp_server.py registers, which satisfies the same
# "in-process tool call" contract without a stdio/subprocess round trip.
_TOOLS = {
    "get_current_datetime": get_current_datetime,
    "calculate": calculate,
    "lookup_candidate_status": lookup_candidate_status,
}


async def call_tool(tool_name: str, arguments: dict) -> str:
    try:
        tool = _TOOLS.get(tool_name)
        if tool is None:
            return f"error: unknown tool '{tool_name}'"
        return tool(**arguments)
    except Exception as exc:
        logger.exception("MCP tool call failed: %s", tool_name)
        return f"error: tool call failed ({exc})"
