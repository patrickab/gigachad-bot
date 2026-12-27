"""Draw a Plotly figure from a Python script an agent or a chat's model wrote, in the disposable sandbox.

- Consumes a `SandboxRunner` (`lib.assistant.agent_sandbox_adapter`); no workspace, no secrets, no model call
- Provides the figure as JSON, or `PlotFailed` with the text its author repairs the script from
- The script runs inside `_WRAPPER`, which also takes a figure the script printed and words the error: only there is the whole
  exception known, the sandbox passes on just the end of a long one
- The answer leaves the sandbox compressed: the sandbox ends a script that prints more than 4 MB, which a figure may exceed
"""

from __future__ import annotations

import base64
import json
from typing import Any
import zlib

from lib.assistant.agent_sandbox_adapter import SandboxRunner, SandboxScriptError

_PROFILE = "gigachad"
_MAX_ERROR_CHARS = 2000
_TIMEOUT_SECONDS = 60.0
# Guards this process's memory; the size a figure may have is the tool's own limit (`genai-host/src/tools/plot.ts`).
_MAX_ANSWER_BYTES = 64 * 1024 * 1024
_TOO_LARGE = "The figure is too large. Draw fewer points."
# How the sandbox words that a script printed too much.
_OUTPUT_LIMIT_ERROR = "command output exceeds"

# Runs in the sandbox. Prints, compressed, the figure the script printed, else the one it left in `fig`, else {"error": ...}.
# Plotly lists every valid property (27,000 characters for a layout) between the wrong name and its suggestion: that list goes.
# It also lists every allowed value, 400 for a marker symbol: of a long list only those like the wrong one stay, else some examples.
_WRAPPER = r"""
import base64, contextlib, difflib, io, json, re, traceback, zlib

SCRIPT = __SCRIPT__
NAME = "script.py"


def is_figure(text):
    try:
        figure = json.loads(text)
    except ValueError:
        return False
    return isinstance(figure, dict) and isinstance(figure.get("data"), list)


def shorten(match, received):
    names = [name for name in re.findall(r"'([^']*)'", match[0]) if not name.isdigit()]
    if not names:
        return match[0]
    close = difflib.get_close_matches(received, names, n=5)
    return f"{close or names[:8]} and {len(names) - len(close or names[:8])} others"


def explain(error):
    lines = SCRIPT.splitlines()
    numbers = [frame.lineno for frame in traceback.extract_tb(error.__traceback__) if frame.filename == NAME]
    where = [f"line {number}: {lines[number - 1].strip()}" for number in numbers]
    what = "".join(traceback.format_exception_only(error)).strip()
    what = re.sub(r"\n\s*Valid properties:\n.*?(?=\nDid you mean|\nBad property path|\Z)", "\n", what, flags=re.DOTALL)
    received = re.search(r"Received value: '(.*)'", what)
    what = re.sub(r"\[[^\[\]]{300,}\]", lambda match: shorten(match, received[1] if received else ""), what)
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
    seen = printed.getvalue().strip()[-1000:]
    what = "The script drew no figure. Assign it to fig."
    return json.dumps({"error": f"{what}\nIt printed:\n{seen}" if seen else what})


print(base64.b64encode(zlib.compress(run().encode())).decode())
"""


class PlotFailed(Exception):
    """The script failed or printed no figure; the message says why."""


async def draw(runner: SandboxRunner, script: str) -> dict[str, Any]:
    """The Plotly figure *script* leaves in `fig` or prints as JSON."""
    wrapped = _WRAPPER.replace("__SCRIPT__", repr(script))
    try:
        output = await runner.run_script(wrapped, profile=_PROFILE, interpreter="venv", timeout=_TIMEOUT_SECONDS)
    except SandboxScriptError as error:
        if _OUTPUT_LIMIT_ERROR in str(error):
            raise PlotFailed(_TOO_LARGE) from error
        raise PlotFailed(str(error)[-_MAX_ERROR_CHARS:]) from error
    try:
        unpacker = zlib.decompressobj()
        unpacked = unpacker.decompress(base64.b64decode(output, validate=False), _MAX_ANSWER_BYTES)
        if unpacker.unconsumed_tail:
            raise PlotFailed(_TOO_LARGE)
        answer = json.loads(unpacked)
    except (ValueError, zlib.error) as error:
        raise PlotFailed("The script ended before its figure was drawn.") from error
    if "error" in answer:
        raise PlotFailed(answer["error"][:_MAX_ERROR_CHARS])
    return answer
