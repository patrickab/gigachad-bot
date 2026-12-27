"""One turn of the plain chat's tool loop, with the tools and their runner chosen by the test (package assistant)."""

from typing import Any

from config import TEST_MODEL
from lib.assistant import toolcalling


def tool(name: str = "web_search") -> toolcalling.Tool:
    return toolcalling.Tool(name, f"{name} description", {"type": "object", "properties": {}})


async def evidence(_call: toolcalling.ToolCall, _stage: toolcalling.Stage) -> toolcalling.ToolOutcome:
    """A tool that always finds something."""
    return toolcalling.ToolOutcome(content="evidence")


def tool_turn(**overrides: Any) -> Any:
    """The event generator of one turn; the caller fakes ``completions.stream``."""
    turn: dict[str, Any] = {
        "model": TEST_MODEL,
        "user_msg": "who won?",
        "history": [],
        "system_prompt": "be terse",
        "tools": [tool()],
        "run": evidence,
        "guidance": "guidance",
    }
    return toolcalling.stream_tool_turn(**(turn | overrides))


async def collect_tool_turn(**overrides: Any) -> list[tuple[str, Any]]:
    return [event async for event in tool_turn(**overrides)]
