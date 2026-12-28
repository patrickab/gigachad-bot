"""Draws a Plotly figure from a Python script a model wrote, in the disposable sandbox."""

from __future__ import annotations

import base64
import json
from typing import Any
import zlib

from lib.assistant.agent_sandbox_adapter import SandboxRunner, SandboxScriptError

_PROFILE = "gigachad"
_MAX_ERROR_CHARS = 2000
_TIMEOUT_SECONDS = 60.0
# Below the sandbox's limit: only a script that is ended from inside can name the line that took so long.
_SCRIPT_SECONDS = 50
# Guards this process's memory. The size a figure may have is limited in genai-host/src/tools/plot.ts.
_MAX_ANSWER_BYTES = 64 * 1024 * 1024
_TOO_LARGE = "The figure is too large. Draw fewer points."
# How the sandbox words that a script printed too much.
_OUTPUT_LIMIT_ERROR = "command output exceeds"

# Prints the figure the script left in `fig`, else {"error": ...}, compressed: the sandbox ends a script that prints over 4 MB.
# It never rounds the figure's numbers to save space: Plotly bins and colours by them.
# Out of Plotly's errors it cuts the lists of every valid property and value, which are up to 27,000 characters long.
_WRAPPER = r"""
import base64, contextlib, difflib, io, json, re, signal, traceback, zlib

SCRIPT = __SCRIPT__
NAME = "script.py"


# No Exception, which a script may catch itself.
class TooSlow(BaseException):
    pass


def end_script(*_):
    raise TooSlow("The script ran longer than __SECONDS__ s. Draw fewer points or use numpy instead of loops.")


# Takes the traces that never change out of the frames: they stay as the figure draws them.
def without_repeats(figure):
    frames = [frame for frame in figure.get("frames") or [] if frame.get("data")]
    # Plotly takes other things than a list here, whose meaning is not ours to guess
    if not all(isinstance(frame.get("traces") or [], list) for frame in frames):
        return figure
    drawn = [json.dumps(trace) for trace in figure["data"]]
    parts = [list(zip(frame.get("traces") or range(len(frame["data"])), frame["data"])) for frame in frames]
    changing = {index for part in parts for index, trace in part if index >= len(drawn) or json.dumps(trace) != drawn[index]}
    for frame, part in zip(frames, parts):
        kept = [(index, trace) for index, trace in part if index in changing]
        if len(kept) < len(part):
            frame["traces"], frame["data"] = [index for index, _ in kept], [trace for _, trace in kept]
    return figure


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
    signal.signal(signal.SIGALRM, end_script)
    signal.alarm(__SECONDS__)
    try:
        try:
            with contextlib.redirect_stdout(printed):
                exec(compile(SCRIPT, NAME, "exec", dont_inherit=True), namespace)
        finally:
            signal.alarm(0)
        figure = namespace.get("fig")
        if hasattr(figure, "to_json"):
            return json.dumps(without_repeats(json.loads(figure.to_json())))
    except (Exception, TooSlow) as error:
        return json.dumps({"error": explain(error)})
    seen = printed.getvalue().strip()[-1000:]
    what = "The script drew no figure. Assign it to fig."
    return json.dumps({"error": f"{what}\nIt printed:\n{seen}" if seen else what})


print(base64.b64encode(zlib.compress(run().encode())).decode())
"""


class PlotFailed(Exception):
    """The script failed or left no figure. The message tells its author why."""


async def draw(runner: SandboxRunner, script: str) -> dict[str, Any]:
    """The Plotly figure *script* leaves in `fig`."""
    wrapped = _WRAPPER.replace("__SECONDS__", str(_SCRIPT_SECONDS)).replace("__SCRIPT__", repr(script))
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
