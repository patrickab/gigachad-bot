"""Draw a Plotly figure from a Python script an agent wrote, in the disposable sandbox.

- Consumes a `SandboxRunner` (`lib.assistant.agent_sandbox_adapter`); no workspace, no secrets, no model call
- Provides the figure as JSON, or `PlotFailed` with the text its author repairs the script from
- The script runs inside `_WRAPPER`, which forgives a missing or additional print and words the error: only there is the whole
  exception known, the sandbox passes on just the end of a long one
"""

from __future__ import annotations

import json
from typing import Any

from lib.assistant.agent_sandbox_adapter import SandboxRunner, SandboxScriptError
from lib.assistant.sandbox_service import SCRIPT_TIMEOUT_SECONDS

_PROFILE = "gigachad"
_MAX_ERROR_CHARS = 2000

# Runs in the sandbox. Prints the figure the script printed, else the one it left in `fig`, else {"error": ...}.
# Plotly lists every valid property (27,000 characters for a layout) between the wrong name and its suggestion: that list goes.
_WRAPPER = r"""
import contextlib, io, json, re, traceback

SCRIPT = __SCRIPT__
NAME = "script.py"


def is_figure(text):
    try:
        figure = json.loads(text)
    except ValueError:
        return False
    return isinstance(figure, dict) and isinstance(figure.get("data"), list)


def explain(error):
    lines = SCRIPT.splitlines()
    numbers = [frame.lineno for frame in traceback.extract_tb(error.__traceback__) if frame.filename == NAME]
    where = [f"line {number}: {lines[number - 1].strip()}" for number in numbers]
    what = "".join(traceback.format_exception_only(error)).strip()
    what = re.sub(r"\n\s*Valid properties:\n.*?(?=\nDid you mean|\nBad property path|\Z)", "\n", what, flags=re.DOTALL)
    return "\n".join([*where, what])


def run():
    namespace = {"__name__": "__main__"}
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            exec(compile(SCRIPT, NAME, "exec", dont_inherit=True), namespace)
            if is_figure(printed.getvalue()):
                return printed.getvalue()
            figure = namespace.get("fig")
            if hasattr(figure, "to_json"):
                return figure.to_json()
    except Exception as error:
        return json.dumps({"error": explain(error)})
    return json.dumps({"error": "The script drew no figure. Assign it to fig and end with print(fig.to_json())."})


print(run())
"""


class PlotFailed(Exception):
    """The script failed or printed no figure; the message says why."""


async def draw(runner: SandboxRunner, script: str) -> dict[str, Any]:
    """The Plotly figure *script* prints with `print(fig.to_json())` or leaves in `fig`."""
    wrapped = _WRAPPER.replace("__SCRIPT__", repr(script))
    try:
        output = await runner.run_script(wrapped, profile=_PROFILE, interpreter="venv", timeout=SCRIPT_TIMEOUT_SECONDS)
    except SandboxScriptError as error:
        raise PlotFailed(str(error)[-_MAX_ERROR_CHARS:]) from error
    try:
        answer = json.loads(output)
    except json.JSONDecodeError as error:
        raise PlotFailed("The script ended before its figure was drawn.") from error
    if "error" in answer:
        raise PlotFailed(answer["error"][:_MAX_ERROR_CHARS])
    return answer
