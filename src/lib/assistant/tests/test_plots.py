"""`lib.assistant.plots` with the script really run, outside the sandbox: what counts as a figure, and what its author is told."""

import subprocess
import sys

import pytest

from lib.assistant import plots
from lib.assistant.agent_sandbox_adapter import SandboxScriptError
from lib.assistant.plots import PlotFailed

_FIGURE = "import plotly.graph_objects as go\nfig = go.Figure(go.Scatter(x=[1], y=[2]))\n"


class _LocalPython:
    async def run_script(self, script: str, *, profile: str, interpreter: str, timeout: float) -> str:
        return subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True, timeout=timeout).stdout


class _Killed:
    async def run_script(self, script: str, *, profile: str, interpreter: str, timeout: float) -> str:
        raise SandboxScriptError("x" * 5000 + "timed out")


async def _error(script: str) -> str:
    with pytest.raises(PlotFailed) as failure:
        await plots.draw(_LocalPython(), script)
    return str(failure.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ending",
    [
        "print(fig.to_json())",
        "",
        "print('done')\nprint(fig.to_json())",
        "chart = fig; del fig; print(chart.to_json())",
    ],
)
async def test_draw_answers_the_figure_with_or_without_its_print(ending: str) -> None:
    figure = await plots.draw(_LocalPython(), _FIGURE + ending)
    assert figure["data"][0]["type"] == "scatter"


@pytest.mark.asyncio
@pytest.mark.parametrize("script", ["", "print('hello')", "print([])", "fig = 3"])
async def test_draw_refuses_a_script_without_a_figure(script: str) -> None:
    assert "drew no figure" in await _error(script)


@pytest.mark.asyncio
async def test_an_unknown_property_is_named_without_the_list_of_all_others() -> None:
    error = await _error(_FIGURE + "fig.update_layout(y2axis=dict(title='a'))")
    assert error.startswith("line 3: fig.update_layout(y2axis=dict(title='a'))")
    assert "'y2axis'" in error
    assert 'Did you mean "yaxis"?' in error
    assert len(error) < 400


@pytest.mark.asyncio
async def test_an_invalid_value_keeps_what_is_allowed() -> None:
    error = await _error(_FIGURE + "fig.add_annotation(x=0, y=0, text='a', xref='x1 domain')")
    assert "'x1 domain'" in error
    assert "'paper'" in error
    assert "basevalidators" not in error


@pytest.mark.asyncio
async def test_a_syntax_error_names_its_line() -> None:
    error = await _error("x = 1\ny = (")
    assert "line 2" in error
    assert "SyntaxError" in error


@pytest.mark.asyncio
async def test_a_killed_script_keeps_the_end_of_the_error() -> None:
    with pytest.raises(PlotFailed) as failure:
        await plots.draw(_Killed(), "script")
    assert str(failure.value).endswith("timed out")
    assert len(str(failure.value)) == 2000
