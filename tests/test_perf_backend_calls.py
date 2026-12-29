"""Tests of the performance records and traces of the backend's calls to programs and genai-host."""

import json
from pathlib import Path

import httpx
import pytest

from lib.factory_client import factory_cli
from lib.foundation import perf
from lib.foundation.git import git_text
from lib.model_access import completions, genai_host
from tests.shell import fake_command
from tests.support.perf_records import perf_dir_fixture, stop_and_read_records  # noqa: F401


@pytest.fixture
def recording_dir(perf_dir: Path) -> Path:
    perf.start_recording("backend", "dev")
    return perf_dir


def test_a_git_record_is_named_after_the_subcommand_and_holds_no_argument(recording_dir: Path, tmp_path: Path) -> None:
    repository = tmp_path / "secret-repository"
    repository.mkdir()
    git_text(repository, "init", "--quiet")

    git_text(repository, "-c", "user.name=secret-user", "--git-dir", ".git", "config", "--get", "user.name")

    records = stop_and_read_records(recording_dir)
    assert [(record["area"], record["name"]) for record in records] == [("child.git", "init"), ("child.git", "config")]
    assert "secret" not in json.dumps(records)


async def test_a_factory_record_is_named_after_the_action_and_holds_no_param(
    recording_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_command(tmp_path, "factory", "echo '{\"result\": null}'\n")
    monkeypatch.setenv("AGENT_FACTORY_CLI", str(tmp_path / "factory"))

    await factory_cli.factory_call("tasks.get", {"id": "secret-task"}, origin="secret-session")

    records = stop_and_read_records(recording_dir)
    assert [(record["area"], record["name"]) for record in records] == [("child.factory", "tasks.get")]
    assert "secret" not in json.dumps(records)


@pytest.fixture
def gateway_traces(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """A genai-host that answers every request, and the trace each one brought."""
    import openai

    traces: list[str | None] = []

    def handle(request: httpx.Request) -> httpx.Response:
        traces.append(request.headers.get("x-trace-id"))
        if not request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json={})
        return httpx.Response(200, content=b"data: [DONE]\n\n")

    transport = httpx.MockTransport(handle)

    def async_client(base_url: str, api_key: str) -> openai.AsyncOpenAI:
        return openai.AsyncOpenAI(base_url=base_url, api_key=api_key, http_client=httpx.AsyncClient(transport=transport))

    monkeypatch.setattr(genai_host, "token", lambda: "gateway-token")
    monkeypatch.setattr(genai_host, "_transport", transport)
    monkeypatch.setattr(completions, "_async_client", async_client)
    return traces


async def test_every_request_to_genai_host_carries_the_trace(gateway_traces: list[str | None]) -> None:
    with perf.action("trace-of-browser"):
        await genai_host.send_request("GET", "/logins")
        [part async for part in completions.stream_text("anthropic/claude-haiku-5-5", [])]

    assert gateway_traces == ["trace-of-browser"] * 2


async def test_a_completions_time_counts_as_model_time_of_the_action(
    recording_dir: Path, gateway_traces: list[str | None]
) -> None:
    with perf.action(None) as action:
        [part async for part in completions.stream_text("anthropic/claude-haiku-5-5", [])]

    (record,) = stop_and_read_records(recording_dir)
    assert (record["area"], record["name"]) == ("model.completion", "anthropic/claude-haiku-5-5")
    assert action.model_ms >= record["ms"] > 0
