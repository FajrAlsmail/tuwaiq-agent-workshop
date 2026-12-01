"""
tools.py - Session 1: the tool registry.

A tool is a normal Python function that the agent may ask us to run. The LLM cannot run
code; it can only write a request such as

    {"tool": "calculator", "args": {"expression": "50 * 3"}}

The registry (TOOLS) lists every tool with a description and its arguments, so we can
  1. tell the LLM which tools exist   -> describe_tools()
  2. check each request before running it -> validate_call()
  3. run it                           -> run_tool()

Tools here: search_docs (Session 3 as a tool), calculator and get_deadline. The shared
conversation loop lives in agent.py and calls the registry helpers defined here.
"""
import ast
import csv
import operator
from datetime import date, datetime

import answer
import config
import rag


# ---------------------------------------------------------------- tool 1: document search
def search_docs(query):
    """Search the documents (the index from Session 3) and return the best chunks, labelled."""
    hits = [hit for hit in rag.search(rag.get_store(), query) if hit["score"] >= config.MIN_SCORE]
    if not hits:
        return "No matching documents."
    return answer.format_sources(hits)


# ---------------------------------------------------------------- tool 2: calculator
OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def calculator(expression):
    """Work out an arithmetic expression such as '12 * (3 + 4)'.
    We never use eval(): it would let the LLM run any Python code it likes."""

    def evaluate(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](evaluate(node.operand))
        raise ValueError(f"'{ast.unparse(node)}' is not allowed; use numbers and + - * / ** ( )")

    result = evaluate(ast.parse(expression, mode="eval").body)
    return round(result, 6) if isinstance(result, float) else result


# ---------------------------------------------------------------- tool 3: deadline lookup
def load_deadlines():
    """Read data/deadlines.csv (config.DEADLINES_FILE): {name: row}, each row with 'date' and 'note'."""
    with open(config.DEADLINES_FILE, encoding="utf-8") as f:
        return {row["name"]: row for row in csv.DictReader(f)}


def find_deadline(name, deadlines):
    """The deadline called `name`, ignoring upper/lower case ("final exams begin" finds
    "Final exams begin"), or None if there is none."""
    for known in deadlines:
        if known.lower() == name.strip().lower():
            return known
    return None


def parse_date(text):
    """Read a date written as YYYY-MM-DD, e.g. 2026-11-26."""
    return datetime.strptime(text, "%Y-%m-%d").date()


def startup_cost(registration_fee, license_fee,
                 monthly_expenses, months, other_costs):

    values = [
        registration_fee, license_fee,
        monthly_expenses, months, other_costs
    ]

    if any(v < 0 for v in values):
        raise ValueError("Values cannot be negative.")

    initial_cost = (
        registration_fee + license_fee + other_costs
    )

    operating_cost = monthly_expenses * months

    return {
        "initial_cost_SAR": initial_cost,
        "operating_cost_SAR": operating_cost,
        "total_cost_SAR": initial_cost + operating_cost
    }

def funding_gap(total_cost, available_capital,
                confirmed_funding):

    if min(total_cost, available_capital,
           confirmed_funding) < 0:
        raise ValueError("Values cannot be negative.")

    available = available_capital + confirmed_funding
    gap = max(0, total_cost - available)

    return {
        "required_capital_SAR": total_cost,
        "available_capital_SAR": available,
        "funding_gap_SAR": gap,
        "fully_funded": gap == 0
    }

# ---------------------------------------------------------------- the registry
TOOLS = {
    "search_docs": {
        "function": search_docs,
        "description": (
            "Search official startup documents for "
            "regulations, funding and requirements."
        ),
        "args": {"query": str},
    },

    "calculator": {
        "function": calculator,
        "description": "Evaluate arithmetic expressions.",
        "args": {"expression": str},
    },

    "startup_cost": {
        "function": startup_cost,
        "description": (
            "Calculate startup and operating costs in SAR. "
            "Use only documented or user-provided values."
        ),
        "args": {
            "registration_fee": float,
            "license_fee": float,
            "monthly_expenses": float,
            "months": int,
            "other_costs": float,
        },
    },

    "funding_gap": {
        "function": funding_gap,
        "description": (
            "Calculate remaining funding needed after "
            "available capital and confirmed funding."
        ),
        "args": {
            "total_cost": float,
            "available_capital": float,
            "confirmed_funding": float,
        },
    },
}

def describe_registry(registry):
    """Describe any registry with the standard tool metadata shape."""
    lines = []
    for name, tool in registry.items():
        args = ", ".join(f"{arg}: {kind.__name__}" for arg, kind in tool["args"].items())
        lines.append(f"- {name}({args}): {tool['description']}")
    return "\n".join(lines)


def describe_tools():
    """Describe the Q&A agent's tools for its system prompt."""
    return describe_registry(TOOLS)


def validate_call(call):

    name = call.get("tool")
    args = call.get("args")

    if not isinstance(name, str) or name not in TOOLS:
        return "Unknown tool."

    if not isinstance(args, dict):
        return "Arguments must be a dictionary."

    expected = TOOLS[name]["args"]

    if set(args) != set(expected):
        return f"Expected arguments: {list(expected)}"

    for key, kind in expected.items():

        if kind == float:
            valid = type(args[key]) in (int, float)
        else:
            valid = type(args[key]) is kind

        if not valid:
            return f"Invalid type for argument: {key}"

    return None

def run_tool(call):
    """Run one (already validated) tool call. Errors inside the tool come back as text,
    so the agent can read them instead of crashing."""
    tool = TOOLS[call["tool"]]
    try:
        return str(tool["function"](**call["args"]))
    except Exception as e:
        return f"Error from {call['tool']}: {e}"
