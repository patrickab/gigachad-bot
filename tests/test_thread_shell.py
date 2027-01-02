import asyncio
from collections.abc import Callable
import os
from pathlib import Path
import shutil
from typing import Any
from uuid import UUID

import pytest

from backend.identity import get_request_identity
from backend.routes import threads
from lib.foundation.upstream import UpstreamUnavailable
from lib.threads import engine, thread_shell
from lib.threads.thread_imports import ImportedThread
from tests.support.database import clean_database_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.routes import request_identity, route_client, route_pool_fixture  # noqa: F401
from tests.support.thread_imports import record_import
from tests.support.threads import (  # noqa: F401
    idle_all_threads_events_fixture,
    install_engine,
    repository_store_fixture,
    thread_owner,
    thread_summary,
)

pytestmark = pytest.mark.usefixtures("clean_database")

THREAD = "mine"
READ_ONLY = "pi-import:old"


class FakeEngine:
    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd
        self.is_read_only = False
        self.sent_texts: list[str] = []
        self.send_failure: Exception | None = None
        self.sent_keys: set[str] = set()
        self.does_sent_turn_know_keys = True

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        return thread_summary(thread_id, cwd=str(self.cwd), is_read_only=self.is_read_only)

    async def send(self, thread_id: str, text: str, images: list[Any], mode: str) -> None:
        if self.send_failure is not None:
            failure, self.send_failure = self.send_failure, None
            raise failure
        self.sent_texts.append(text)

    async def send_once(self, thread_id: str, text: str, images: list[Any], message_key: str) -> engine.SentOnce:
        is_repeat = message_key in self.sent_keys
        if not is_repeat:
            self.sent_keys.add(message_key)
            self.sent_texts.append(text)
        return engine.SentOnce(turn="turn-1", is_repeat=is_repeat)

    async def sent_turn(self, thread_id: str, message_key: str) -> str | None:
        return "turn-1" if self.does_sent_turn_know_keys and message_key in self.sent_keys else None


@pytest.fixture
def fake(monkeypatch, tmp_path: Path) -> FakeEngine:
    fake = FakeEngine(tmp_path)
    install_engine(monkeypatch, fake)
    return fake


@pytest.fixture
def user(pool, tmp_path: Path) -> UUID:
    user_id = thread_owner(pool, THREAD, READ_ONLY)
    record_import(pool, ImportedThread(READ_ONLY, "pi", tmp_path / "old.jsonl", False, None))
    return user_id


def _client(user_id: UUID):
    # Fresh for each call, as a request may reach any backend worker.
    identity = request_identity(user_id=user_id)
    return route_client(threads.router, overrides={get_request_identity: identity})


def _shell(user_id: UUID, command: str, context: bool, thread_id: str = THREAD):
    return _client(user_id).post(f"/api/threads/{thread_id}/shell", json={"command": command, "context": context})


def _notice(user_id: UUID, *words: str) -> str:
    """What a message opens with that carries the output of an `echo` of each of *words*."""
    parts = _client(user_id).get(f"/api/threads/{THREAD}/ui-parts").json()["parts"]
    call_id_of = {part["content"]["command"]: part["callId"] for part in parts}
    call_ids = " ".join(call_id_of[f"echo {word}"] for word in words)
    blocks = "\n\n".join(f"Ran `echo {word}`\n```\n{word}\n\n```" for word in words)
    return f'<agent-notice parts="{call_ids}">\n{blocks}\n</agent-notice {call_ids}>\n\n'


def _send(user_id: UUID, text: str, message_key: str | None = None) -> None:
    body = {"text": text, "mode": "prompt", "message_key": message_key}
    response = _client(user_id).post(f"/api/threads/{THREAD}/send", json=body)
    assert response.status_code == 204


def test_a_run_in_the_threads_folder_is_answered_and_recorded_as_a_ui_part(fake, user, tmp_path):
    (tmp_path / "marker.txt").write_text("")

    response = _shell(user, "ls; echo oops >&2; exit 3", context=False)
    parts = _client(user).get(f"/api/threads/{THREAD}/ui-parts").json()["parts"]

    assert response.json() == {"output": "marker.txt\noops\n", "exitCode": 3, "truncated": False}
    assert [(part["tool"], part["content"]) for part in parts] == [
        (
            "shell",
            {
                "command": "ls; echo oops >&2; exit 3",
                "output": "marker.txt\noops\n",
                "exitCode": 3,
                "truncated": False,
                "context": False,
                "contextPending": False,
            },
        )
    ]


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap is not installed")
def test_a_run_in_a_reading_thread_cannot_change_its_folder(fake, user, tmp_path):
    folder = tmp_path / "repo"
    folder.mkdir()
    fake.cwd, fake.is_read_only = folder, True

    answer = _shell(user, "pwd; touch new.txt; touch ../beside.txt", context=False).json()

    assert answer["output"].startswith(f"{folder}\n") and "Read-only file system" in answer["output"]
    assert (answer["exitCode"], list(folder.iterdir()), (tmp_path / "beside.txt").exists()) == (0, [], True)


def test_context_output_is_prepended_to_the_next_send_exactly_once(fake, user):
    _shell(user, "echo first", context=True)
    _shell(user, "echo second", context=True)

    _send(user, "explain")
    _send(user, "again")

    assert fake.sent_texts == [
        f"{_notice(user, 'first', 'second')}explain",
        "again",
    ]


def test_output_without_context_never_reaches_a_send(fake, user):
    _shell(user, "echo private", context=False)

    _send(user, "hello")

    assert fake.sent_texts == ["hello"]


def test_a_refused_send_keeps_the_context_for_the_next_one(fake, user):
    _shell(user, "echo kept", context=True)
    fake.send_failure = UpstreamUnavailable("engine down")

    refused = _client(user).post(f"/api/threads/{THREAD}/send", json={"text": "lost", "mode": "prompt"})
    _send(user, "retry")

    assert refused.status_code == 503
    assert fake.sent_texts == [f"{_notice(user, 'kept')}retry"]


@pytest.mark.parametrize("does_sent_turn_know_keys", [True, False], ids=["known-to-sentTurn", "known-to-sendOnce-only"])
def test_a_repeated_send_leaves_the_context_to_the_next_one(fake, user, does_sent_turn_know_keys):
    fake.does_sent_turn_know_keys = does_sent_turn_know_keys
    _shell(user, "echo first", context=True)
    _send(user, "explain", "key-1")
    _shell(user, "echo second", context=True)

    _send(user, "explain", "key-1")
    _send(user, "next", "key-2")

    assert fake.sent_texts == [
        f"{_notice(user, 'first')}explain",
        f"{_notice(user, 'second')}next",
    ]


def test_long_output_keeps_its_last_2000_lines(fake, user):
    answer = _shell(user, "seq 1 3000", context=False).json()

    lines = answer["output"].rstrip("\n").split("\n")
    assert answer["truncated"] is True
    assert (len(lines), lines[0], lines[-1]) == (1999, "1002", "3000")


async def _wait_until(is_met: Callable[[], bool]) -> None:
    async with asyncio.timeout(10):
        while not is_met():
            await asyncio.sleep(0.02)


def _is_gone(process_id: int) -> bool:
    try:
        stat = Path(f"/proc/{process_id}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return True
    return stat.rpartition(")")[2].split()[0] == "Z"


async def _wait_until_gone(process_ids: str) -> None:
    for process_id in process_ids.split():
        await _wait_until(lambda process_id=int(process_id): _is_gone(process_id))


async def test_a_command_finds_only_the_handed_on_variables(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", os.environ["PATH"] + ":/made-up/bin")
    monkeypatch.setenv("FACTORY_TASK", "made-up-task")
    monkeypatch.setenv("OPENAI_API_KEY", "made-up-key")
    monkeypatch.setenv("MADE_UP_VARIABLE", "made-up-value")
    monkeypatch.setenv("GIGACHAD_DATABASE_URL", "postgresql://made-up")
    withheld = "${OPENAI_API_KEY-unset} ${MADE_UP_VARIABLE-unset} ${GIGACHAD_DATABASE_URL-unset}"

    run = await thread_shell.run_shell(f'echo "{withheld} $FACTORY_TASK $HOME"; echo "$PATH"', tmp_path)

    variables, path = run.output.splitlines()
    assert variables == f"unset unset unset made-up-task {tmp_path}"
    assert "/made-up/bin" in path.split(":")


async def test_a_background_child_holds_up_no_answer_and_outlives_it(tmp_path):
    go, survived = tmp_path / "go", tmp_path / "survived"
    child = "until [ -e go ]; do sleep 0.02; done; echo late; echo later; touch survived"
    try:
        async with asyncio.timeout(10):
            run = await thread_shell.run_shell(f"({child}) & echo started", tmp_path)
        is_child_done_at_answer = survived.exists()
        go.touch()
        await _wait_until(survived.exists)
    finally:
        go.touch()

    assert run == thread_shell.ShellRun("started\n", 0, False)
    assert not is_child_done_at_answer


COMMAND_WITH_CHILD = "sleep 60 & echo $$ $! > starting; mv starting started; echo out; wait"


async def test_a_timed_out_command_leaves_no_process_behind(monkeypatch, tmp_path):
    monkeypatch.setattr(thread_shell, "SHELL_TIMEOUT_SECONDS", 2.0)

    run = await thread_shell.run_shell(COMMAND_WITH_CHILD, tmp_path)

    assert run == thread_shell.ShellRun("out\n\n[killed after 2 s]", None, False)
    await _wait_until_gone((tmp_path / "started").read_text())


async def test_a_cancelled_command_leaves_no_process_behind(tmp_path):
    running = asyncio.create_task(thread_shell.run_shell(COMMAND_WITH_CHILD, tmp_path))
    await _wait_until((tmp_path / "started").exists)

    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    await _wait_until_gone((tmp_path / "started").read_text())


def test_a_read_only_import_refuses_a_run(fake, user):
    response = _shell(user, "echo never", context=True, thread_id=READ_ONLY)

    assert response.status_code == 409
    assert _client(user).get(f"/api/threads/{READ_ONLY}/ui-parts").json() == {"parts": []}


def test_a_skill_call_sends_the_skill_first_then_the_output_and_the_request(fake, user, monkeypatch):
    async def library_skill(name: str) -> engine.Skill | None:
        if name not in {"review", "3d.review"}:
            return None
        return engine.Skill(name=name, description=None, path="/lib/review/SKILL.md", directory="/lib/review", content="Read it.")

    monkeypatch.setattr(engine, "skill", library_skill)
    block = '<skill name="review" location="/lib/review/SKILL.md">\nReferences are relative to /lib/review.\n\nRead it.\n</skill>'
    _shell(user, "echo out", context=True)

    _send(user, "$review the last\ncommit")
    _send(user, "/skill:review")
    _send(user, "$3d.review")
    _send(user, "$x^2$ grows")
    _send(user, "$unknown now")
    _send(user, "/skill:unknown now")
    _send(user, "see /skill:review")

    assert fake.sent_texts == [
        f"{block}\n\n{_notice(user, 'out')}the last\ncommit",
        block,
        block.replace('name="review"', 'name="3d.review"'),
        "$x^2$ grows",
        "$unknown now",
        "/skill:unknown now",
        "see /skill:review",
    ]
