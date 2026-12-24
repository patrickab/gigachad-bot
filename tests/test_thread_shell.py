"""The Pi tab's `!`/`!!` on threads: a run is a UI part; `!` output reaches the next send exactly once, `!!` never."""

from pathlib import Path
import shutil
from typing import Any
from uuid import UUID

import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import threads
from lib import engine
from lib.thread_imports import ImportedThread
from lib.thread_owners import ThreadOwners
from lib.upstream import UpstreamUnavailable
from tests.conftest import create_user
from tests.support.routes import route_client
from tests.support.thread_imports import record_import

pytestmark = pytest.mark.usefixtures("clean_database")

THREAD = "mine"
READ_ONLY = "pi-import:old"


class FakeEngine:
    """`get_thread` answers *cwd*; `send` records each text, or raises `send_failure` once."""

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd
        self.is_read_only = False
        self.sent_texts: list[str] = []
        self.send_failure: Exception | None = None

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        return engine.ThreadSummary(
            thread_id=thread_id,
            title=None,
            cwd=str(self.cwd),
            harness="pi",
            model=engine.ModelRef(harness="pi", model="sonnet"),
            created_at="2026-11-19T10:00:00Z",
            updated_at="2026-11-19T10:00:00Z",
            status="idle",
            archived=False,
            pinned=False,
            is_read_only=self.is_read_only,
        )

    async def send(self, thread_id: str, text: str, images: list[Any], mode: str) -> None:
        if self.send_failure is not None:
            failure, self.send_failure = self.send_failure, None
            raise failure
        self.sent_texts.append(text)


@pytest.fixture
def fake(monkeypatch, tmp_path: Path) -> FakeEngine:
    fake = FakeEngine(tmp_path)
    monkeypatch.setattr(engine, "get_thread", fake.get_thread)
    monkeypatch.setattr(engine, "send", fake.send)
    return fake


@pytest.fixture
def user(postgres_pool, monkeypatch, tmp_path: Path) -> UUID:
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    user_id = create_user(postgres_pool)
    owners = ThreadOwners(postgres_pool, user_id)
    owners.register(THREAD)
    owners.register(READ_ONLY)
    record_import(postgres_pool, ImportedThread(READ_ONLY, "pi", tmp_path / "old.jsonl", False, None))
    return user_id


def _client(user_id: UUID):
    """A fresh client per call, as a request may reach any backend worker."""
    identity = RequestIdentity(user_id, "someone@example.test", None, has_host_access=True)
    return route_client(threads.router, overrides={get_request_identity: identity})


def _shell(user_id: UUID, command: str, context: bool, thread_id: str = THREAD):
    return _client(user_id).post(f"/api/threads/{thread_id}/shell", json={"command": command, "context": context})


def _send(user_id: UUID, text: str) -> None:
    response = _client(user_id).post(f"/api/threads/{THREAD}/send", json={"text": text, "mode": "prompt"})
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
        "Ran `echo first`\n```\nfirst\n\n```\n\nRan `echo second`\n```\nsecond\n\n```\n\nexplain",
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
    assert fake.sent_texts == ["Ran `echo kept`\n```\nkept\n\n```\n\nretry"]


def test_long_output_keeps_its_last_2000_lines(fake, user):
    answer = _shell(user, "seq 1 3000", context=False).json()

    lines = answer["output"].rstrip("\n").split("\n")
    assert answer["truncated"] is True
    assert (len(lines), lines[0], lines[-1]) == (1999, "1002", "3000")


def test_a_read_only_import_refuses_a_run(fake, user):
    response = _shell(user, "echo never", context=True, thread_id=READ_ONLY)

    assert response.status_code == 409
    assert _client(user).get(f"/api/threads/{READ_ONLY}/ui-parts").json() == {"parts": []}


def test_a_skill_call_sends_the_skill_first_then_the_output_and_the_request(fake, user, monkeypatch):
    async def library_skill(name: str) -> engine.Skill | None:
        if name != "review":
            return None
        return engine.Skill(name=name, description=None, path="/lib/review/SKILL.md", directory="/lib/review", content="Read it.")

    monkeypatch.setattr(engine, "skill", library_skill)
    block = '<skill name="review" location="/lib/review/SKILL.md">\nReferences are relative to /lib/review.\n\nRead it.\n</skill>'
    _shell(user, "echo out", context=True)

    _send(user, "/skill:review the last\ncommit")
    _send(user, "/skill:review")
    _send(user, "/skill:unknown now")
    _send(user, "see /skill:review")

    assert fake.sent_texts == [
        f"{block}\n\nRan `echo out`\n```\nout\n\n```\n\nthe last\ncommit",
        block,
        "/skill:unknown now",
        "see /skill:review",
    ]
