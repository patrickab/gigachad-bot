"""sandbox_plot writes a script with the LLM, repairs it once, then hands the plot to the workspace agent."""

from typing import Any

import pytest

from config import TEST_MODEL
from lib.assistant import tools
from lib.assistant.agent_sandbox_adapter import SandboxScriptError
from lib.assistant.sandbox_service import SandboxToolResult
from lib.assistant.tool_context import ToolContext, ToolOptions
from lib.assistant.toolcalling import ToolOutcome
from lib.model_access import completions
from tests.support.assistant import SandboxServiceStub

PLOT_REQUEST = {"chat_id": "chat-1", "tool_call_id": "call-1", "user_msg": "Plot the trend"}


async def _plot(sandbox: SandboxServiceStub, **context: Any) -> ToolOutcome:
    """Run sandbox_plot through the dispatcher against *sandbox*."""
    ctx = ToolContext(model=TEST_MODEL, opts=ToolOptions(), sandbox_service=sandbox, **context)
    return await tools.BUILTIN_TOOLS.execute("sandbox_plot", {}, ctx)


async def test_sandbox_plot_repairs_fast_script_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox = SandboxServiceStub("unused")
    generation_calls: list[dict[str, Any]] = []
    replies = iter(["```python\nbroken script\n```", "repaired script"])

    def reply(model: str, messages: list[dict[str, Any]], **_kwargs: Any) -> str:
        generation_calls.append({"model": model, "user_msg": messages[-1]["content"]})
        return next(replies)

    async def run_script(script: str, **_kwargs: Any) -> str:
        sandbox.scripts.append(script)
        if script == "broken script":
            raise SandboxScriptError("repairable script failure")
        return '{"data": [{"type": "bar"}], "layout": {}}'

    monkeypatch.setattr(completions, "text", reply)
    monkeypatch.setattr(sandbox, "run_script", run_script)

    outcome = await _plot(sandbox, **PLOT_REQUEST)

    assert (outcome.summary, outcome.error) == ("1 trace", None)
    assert outcome.detail == {"figureAsset": f"sandbox/assets/{1:064x}", "script": "repaired script"}
    assert sandbox.figures == [{"data": [{"type": "bar"}], "layout": {}}]
    assert "repaired script" in outcome.content  # The answer round sees the code that actually ran.
    assert sandbox.scripts == ["broken script", "repaired script"]
    assert sandbox.calls == []
    assert len(generation_calls) == 2
    assert generation_calls[0]["user_msg"] == "Plot the trend"
    assert "repairable script failure" in generation_calls[1]["user_msg"]
    assert [call["model"] for call in generation_calls] == [TEST_MODEL, TEST_MODEL]


async def test_sandbox_plot_falls_back_to_the_agent_when_the_script_keeps_failing(monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox = SandboxServiceStub('{"data": [{"type": "scatter"}], "layout": {}}', script_stdout=None)
    monkeypatch.setattr(completions, "text", lambda *_args, **_kwargs: "print(fig.to_json())")

    outcome = await _plot(sandbox, **PLOT_REQUEST)

    assert outcome.error is None
    assert len(sandbox.scripts) == 2  # One repair attempt, then hand over.
    assert [call["scope"] for call in sandbox.calls] == ["sandbox_plot"]
    assert sandbox.calls[0]["prompt"] == "Plot the trend"
    assert "plot.json" in sandbox.calls[0]["append_system"]  # The file the figure is read from.


async def test_sandbox_plot_invalid_output_fails_without_exposing_transcript(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(completions, "text", lambda *_a, **_k: "print(fig.to_json())")
    sandbox = SandboxServiceStub("not json")

    outcome = await _plot(sandbox)

    assert (outcome.summary, outcome.error) == ("Failed", "invalid_figure")
    # The stub's transcript is what must not reach the model, so assert on that exact text.
    assert "hidden transcript" not in outcome.content


async def test_sandbox_plot_runner_failure_reports_its_own_error_not_invalid_figure(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sandbox that never ran (e.g. runtime failure) must not be reported as a bad figure."""
    monkeypatch.setattr(completions, "text", lambda *_a, **_k: "print(fig.to_json())")
    sandbox = SandboxServiceStub(
        "not json",
        invoke_result=SandboxToolResult(
            status="failed",
            summary="The workspace agent could not complete this run.",
            manifest_id=None,
            workspace_changed=False,
            error="runner_error",
        ),
    )

    outcome = await _plot(sandbox)

    assert outcome.error == "runner_error"
    assert outcome.summary == "The workspace agent could not complete this run."
