import ast
import operator
from datetime import datetime, timezone

from fastmcp import FastMCP

mcp = FastMCP("orchestrator-demo-tools")

_MOCK_CANDIDATE_STATUS = {
    "jane doe": "Background verification (BGV) in progress, awaiting education docs.",
}

_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](
            _safe_eval(node.left), _safe_eval(node.right)
        )
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


@mcp.tool()
def get_current_datetime() -> str:
    """Return the current UTC date and time in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


@mcp.tool()
def calculate(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression (+, -, *, /, **)."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval(tree.body)
        return str(result)
    except Exception:
        return "error: could not evaluate expression"


@mcp.tool()
def lookup_candidate_status(name: str) -> str:
    """Mock lookup of a candidate's onboarding/BGV status by name."""
    status = _MOCK_CANDIDATE_STATUS.get(name.strip().lower())
    return status if status else "not found: no record for this name"


if __name__ == "__main__":
    mcp.run()
