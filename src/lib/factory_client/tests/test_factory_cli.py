"""The factory CLI run's contract: answer, origin, refusals, a missing command and the timeout.

- Each test names a stand-in CLI (a shell script in its temp dir) through `AGENT_FACTORY_CLI`, never the installed factory
"""

import asyncio
import json
import os
from pathlib import Path

import pytest

from lib.factory_client import factory_cli
from tests.support.processes import is_running


@pytest.fixture
def use_cli(tmp_path, monkeypatch):
    """Write a stand-in CLI running *body* (a shell script) and name it in `AGENT_FACTORY_CLI`."""

    def write(body: str) -> Path:
        cli = tmp_path / "factory"
        cli.write_text(f"#!/bin/sh\n{body}\n")
        cli.chmod(0o755)
        monkeypatch.setenv("AGENT_FACTORY_CLI", str(cli))
        return cli

    return write


async def test_a_call_sends_action_and_params_and_answers_the_unwrapped_result(use_cli, tmp_path):
    received = tmp_path / "received"
    use_cli(f"""printf '%s\\n' "$@" > {received}; cat >> {received}; echo '{{"result": {{"repos": ["/git/repo"], "n": null}}}}'""")

    assert await factory_cli.factory_call("repos.list", {"repo": "/x"}) == {"repos": ["/git/repo"], "n": None}
    assert received.read_text().splitlines() == ["repos.list", "-", "--call", '{"repo": "/x"}']


async def test_an_action_without_a_result_is_none(use_cli):
    use_cli("echo '{}'")

    assert await factory_cli.factory_call("tasks.remove", {}) is None


async def test_the_origin_runs_the_cli_as_that_session_and_none_leaves_it_unset(use_cli, monkeypatch):
    monkeypatch.delenv("PI_SESSION_ID", raising=False)
    use_cli("""printf '{"result": "%s"}' "${PI_SESSION_ID-unset}" """)

    assert await factory_cli.factory_call("brainstorm.open", {}, origin="session-1") == "session-1"
    assert await factory_cli.factory_call("brainstorm.open", {}) == "unset"
    assert "PI_SESSION_ID" not in os.environ
    with pytest.raises(factory_cli.FactoryCallError) as empty:
        await factory_cli.factory_call("brainstorm.open", {}, origin="")
    assert empty.value.code == "invalid"


async def test_the_cli_gets_the_backends_environment_without_its_database(use_cli, monkeypatch):
    monkeypatch.setenv("GIGACHAD_DATABASE_URL", "postgresql://me@127.0.0.2:5433/gigachad")
    monkeypatch.setenv("PGPASSWORD", "database-secret")
    monkeypatch.setenv("FACTORY_TEST_INHERITED", "kept")
    use_cli("""printf '{"result": "%s %s %s"}' "${GIGACHAD_DATABASE_URL-unset}" "${PGPASSWORD-unset}" "$FACTORY_TEST_INHERITED" """)

    assert await factory_cli.factory_call("repos.list", {}) == "unset unset kept"


async def test_actions_are_the_catalogue_of_factory_actions(use_cli):
    use_cli("""[ "$1 $2" = "actions --json" ] || exit 9; echo '{"repos.list": {"mutates": false}}'""")

    assert await factory_cli.factory_actions() == {"repos.list": {"mutates": False}}


@pytest.mark.parametrize("code", factory_cli.FACTORY_ERROR_CODES)
async def test_a_refusal_on_stdout_is_its_code_message_and_detail(use_cli, code):
    document = json.dumps({"error": {"code": code, "message": "it went wrong", "detail": {"force": True}}})
    # As the real CLI: only `--call` prints the document, any other mode a stderr line without the detail
    use_cli(f"""echo 'factory: busy: other' >&2; [ "$3" = --call ] && echo '{document}'; exit 1""")

    with pytest.raises(factory_cli.FactoryCallError) as refused:
        await factory_cli.factory_call("tasks.remove", {})

    assert (refused.value.code, refused.value.message, refused.value.detail) == (code, "it went wrong", {"force": True})


async def test_a_refusal_only_on_stderr_is_read_from_its_last_refusal_line(use_cli):
    use_cli('echo "factory: busy: earlier" >&2; echo "factory: refused: task 6f1c has unmerged work" >&2; echo "x" >&2; exit 1')

    with pytest.raises(factory_cli.FactoryCallError) as refused:
        await factory_cli.factory_call("tasks.remove", {})

    assert (refused.value.code, refused.value.message, refused.value.detail) == ("refused", "task 6f1c has unmerged work", None)


@pytest.mark.parametrize(
    ("body", "parts"),
    [
        ('echo "first" >&2; echo "disk full" >&2; exit 3', ["exited with 3", "disk full"]),
        ('echo "not json"; echo "last words" >&2', ["exited with 0", "last words"]),
        ('echo "factory: refused: half" >&2; kill -9 $$', ["SIGKILL", "factory: refused: half"]),
    ],
)
async def test_a_run_without_a_factory_answer_is_failed_naming_exit_and_stderr(use_cli, body, parts):
    use_cli(body)

    with pytest.raises(factory_cli.FactoryCallError) as failed:
        await factory_cli.factory_call("repos.list", {})

    assert failed.value.code == "failed"
    assert all(part in failed.value.message for part in parts)


async def test_a_missing_or_non_executable_command_is_factory_plugin_missing(tmp_path, monkeypatch):
    not_executable = tmp_path / "not-executable"
    not_executable.write_text("#!/bin/sh\necho '{}'\n")
    for command in (tmp_path / "absent", not_executable):
        monkeypatch.setenv("AGENT_FACTORY_CLI", str(command))
        for call in (factory_cli.factory_actions(), factory_cli.factory_call("repos.list", {})):
            with pytest.raises(factory_cli.FactoryPluginMissing) as missing:
                await call
            assert str(command) in str(missing.value)
            assert factory_cli.FACTORY_PLUGIN_SOURCE in str(missing.value)


async def test_a_timeout_kills_the_cli_and_fails_the_call(use_cli, tmp_path, monkeypatch):
    pid_file = tmp_path / "pid"
    use_cli(f"echo $$ > {pid_file}; exec sleep 30")
    monkeypatch.setattr(factory_cli, "FACTORY_CALL_TIMEOUT_SECONDS", 0.5)

    with pytest.raises(factory_cli.FactoryCallError) as timed_out:
        await factory_cli.factory_call("tasks.wait", {})

    assert timed_out.value.code == "failed"
    assert "timed out" in timed_out.value.message
    assert not is_running(int(pid_file.read_text()))


async def test_a_call_does_not_block_the_event_loop(use_cli):
    use_cli("""sleep 0.3; echo '{"result": 1}'""")
    ticks = 0

    async def tick() -> None:
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0.01)

    ticker = asyncio.create_task(tick())
    assert await factory_cli.factory_call("repos.list", {}) == 1
    ticker.cancel()

    assert ticks > 5


async def test_equal_reads_share_runs_and_a_call_during_a_run_gets_the_next_ones_answer(monkeypatch):
    runs: list[asyncio.Future[str]] = []

    async def run(action, params, origin=None):
        runs.append(asyncio.get_running_loop().create_future())
        return await runs[-1]

    monkeypatch.setattr(factory_cli, "factory_call", run)
    first = asyncio.create_task(factory_cli.factory_read("waves.list", {}, origin="me"))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    later = [asyncio.create_task(factory_cli.factory_read("waves.list", {}, origin="me")) for _ in range(5)]
    other = asyncio.create_task(factory_cli.factory_read("waves.list", {}, origin="another"))
    await asyncio.sleep(0.01)
    assert len(runs) == 2  # One per origin; the five wait

    later[0].cancel()
    runs[0].set_exception(factory_cli.FactoryCallError("failed", "down"))
    runs[1].set_result("other")
    with pytest.raises(factory_cli.FactoryCallError):
        await first
    assert await other == "other"
    await asyncio.sleep(0.01)
    assert len(runs) == 3
    runs[2].set_result("new")
    assert await asyncio.gather(*later[1:]) == ["new"] * 4

    again = asyncio.create_task(factory_cli.factory_read("waves.list", {}, origin="me"))
    await asyncio.sleep(0.01)
    assert len(runs) == 4  # Nothing is kept: a call after a run reads anew
    runs[3].set_result("newest")
    assert await again == "newest"


async def test_an_action_that_changes_something_is_never_shared(monkeypatch):
    calls: list[str] = []

    async def run(action, params, origin=None):
        calls.append(action)
        await asyncio.sleep(0)

    monkeypatch.setattr(factory_cli, "factory_call", run)
    await asyncio.gather(*(factory_cli.factory_read("tasks.start", {}) for _ in range(3)))
    assert calls == ["tasks.start"] * 3
