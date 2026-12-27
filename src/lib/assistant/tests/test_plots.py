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
async def test_a_script_that_only_looks_at_its_numbers_gets_them() -> None:
    assert (await _error("print(6 * 7)")).endswith("It printed:\n42")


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
@pytest.mark.parametrize(
    ("change", "suggestion"),
    [
        ("fig.update_traces(marker_symbol='circel')", "'circle'"),
        ("fig.add_heatmap(z=[[1]], colorscale='viridi')", "'viridis'"),
        ("fig.update_traces(marker_symbol='qqqq')", "'circle'"),
    ],
)
async def test_a_long_list_of_allowed_values_is_cut_to_the_close_ones(change: str, suggestion: str) -> None:
    error = await _error(_FIGURE + change)
    assert suggestion in error
    assert " others" in error
    assert len(error) < 1100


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


@pytest.mark.asyncio
async def test_a_figure_above_the_sandbox_output_limit_arrives_compressed() -> None:
    printed: list[int] = []

    class Measured(_LocalPython):
        async def run_script(self, script: str, *, profile: str, interpreter: str, timeout: float) -> str:
            output = await super().run_script(script, profile=profile, interpreter=interpreter, timeout=timeout)
            printed.append(len(output))
            return output

    figure = await plots.draw(Measured(), "import json\nprint(json.dumps({'data': [{'y': [0.123456789] * 500_000}]}))")
    assert len(figure["data"][0]["y"]) == 500_000
    assert printed[0] < 4 * 1024 * 1024


@pytest.mark.asyncio
async def test_a_figure_the_sandbox_refuses_says_what_to_do() -> None:
    class Overflowing:
        async def run_script(self, script: str, *, profile: str, interpreter: str, timeout: float) -> str:
            raise SandboxScriptError("command output exceeds 4194304 byte limit")

    with pytest.raises(PlotFailed, match="Draw fewer points"):
        await plots.draw(Overflowing(), "script")


@pytest.mark.asyncio
async def test_an_answer_that_unpacks_too_large_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plots, "_MAX_ANSWER_BYTES", 100)
    assert "Draw fewer points" in await _error(_FIGURE)
