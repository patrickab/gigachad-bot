from datetime import UTC, datetime, timedelta

import pytest

from lib.model_access import provider_usage
from lib.threads import engine, thread_sends
from lib.threads.limit_resumes import CONTINUE_MESSAGE, MAX_RESUMES_PER_PASS, LimitResumes, waiting_thread_ids
from lib.threads.thread_workspaces import MergeUnderway, SessionBusy
from tests.support.database import clean_database_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.threads import (  # noqa: F401
    idle_all_threads_events_fixture,
    install_engine,
    repository_store_fixture,
    thread_owner,
    thread_summary,
)

pytestmark = pytest.mark.usefixtures("clean_database")

LIMIT_ERROR = "429 rate_limit_error: You have reached your usage limit"


class LimitedThreads:
    """An engine whose threads all failed with `error`, and the quota of their provider."""

    def __init__(self) -> None:
        self.error = LIMIT_ERROR
        self.turn = "turn-1"
        self.threads: dict[str, engine.ThreadSummary] = {}
        self.used_up_until: datetime | None = datetime.now(UTC) + timedelta(hours=2)
        self.sent: list[tuple[str, str]] = []
        # What the engine answers for a thread instead of its failure
        self.answers: dict[str, engine.TurnOutcome | Exception | None] = {}
        self.send_error: Exception | None = None

    def add(self, thread_id: str, **fields: object) -> None:
        values = {
            "status": "failed",
            "updated_at": datetime.now(UTC).isoformat(),
            "model": engine.ModelRef(harness="pi", model="anthropic/opus"),
        }
        self.threads[thread_id] = thread_summary(thread_id, **values | fields)

    async def list_threads(self, thread_ids):
        return [self.threads[thread_id] for thread_id in thread_ids if thread_id in self.threads]

    async def latest_turn(self, thread_id):
        return self.turn

    async def turn_outcome(self, thread_id, turn_id):
        answer = self.answers.get(thread_id, engine.TurnOutcome("failed", self.error))
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def limited(monkeypatch) -> LimitedThreads:
    fake = LimitedThreads()
    install_engine(monkeypatch, fake)

    async def send(pool, thread_id, text, *, message_key):
        if fake.send_error is not None:
            raise fake.send_error
        fake.sent.append((thread_id, text))
        fake.add(thread_id, status="running")
        return "turn-2"

    monkeypatch.setattr(thread_sends, "send", send)
    monkeypatch.setattr(provider_usage, "used_up_until", lambda provider: fake.used_up_until)
    return fake


def _status_lines(pool) -> list[str]:
    with pool.connection() as connection:
        return [row[0] for row in connection.execute("SELECT text FROM thread_tool_status").fetchall()]


async def test_a_limited_thread_goes_on_once_there_is_quota_also_after_a_restart(postgres_pool, limited):
    thread_owner(postgres_pool, "a")
    limited.add("a")

    await LimitResumes(postgres_pool).tick()
    await LimitResumes(postgres_pool).tick()

    assert limited.sent == []
    assert "Usage limit reached" in _status_lines(postgres_pool)[0]

    limited.used_up_until = None
    resumes = LimitResumes(postgres_pool)
    await resumes.tick()
    await resumes.tick()

    assert limited.sent == [("a", CONTINUE_MESSAGE)]
    assert _status_lines(postgres_pool) == []


@pytest.mark.parametrize(
    ("error", "is_used_up", "fields"),
    [
        ("boom", True, {}),
        (LIMIT_ERROR, False, {}),
        (LIMIT_ERROR, True, {"archived": True}),
        (LIMIT_ERROR, True, {"updated_at": "2026-01-01T00:00:00+00:00"}),
    ],
    ids=["another failure", "a throttled login with room", "archived", "an old failure"],
)
async def test_no_other_failure_makes_a_thread_go_on(postgres_pool, limited, error, is_used_up, fields):
    thread_owner(postgres_pool, "a")
    limited.add("a", **fields)
    limited.error = error
    limited.used_up_until = limited.used_up_until if is_used_up else None
    resumes = LimitResumes(postgres_pool)

    await resumes.tick()
    limited.used_up_until = None
    await resumes.tick()

    assert limited.sent == []


@pytest.mark.parametrize("change", ["running", "later turn", "archived"])
async def test_what_the_user_does_meanwhile_ends_the_wait(postgres_pool, limited, change):
    thread_owner(postgres_pool, "a")
    limited.add("a")
    resumes = LimitResumes(postgres_pool)
    await resumes.tick()

    limited.used_up_until = None
    if change == "later turn":
        limited.turn = "turn-2"
        limited.error = "boom"
        limited.add("a")
    else:
        limited.add("a", **({"archived": True} if change == "archived" else {"status": "running"}))
    await resumes.tick()

    assert limited.sent == []
    assert _status_lines(postgres_pool) == []


async def test_a_thread_moved_to_read_the_main_checkout_goes_on_too(postgres_pool, limited):
    thread_owner(postgres_pool, "a")
    limited.add("a")
    resumes = LimitResumes(postgres_pool)
    await resumes.tick()

    limited.add("a", is_read_only=True)
    limited.used_up_until = None
    await resumes.tick()

    assert limited.sent == [("a", CONTINUE_MESSAGE)]


@pytest.mark.parametrize("is_quota_back_first", [False, True])
async def test_a_newer_turn_stopped_by_the_same_limit_goes_on_too(postgres_pool, limited, is_quota_back_first):
    thread_owner(postgres_pool, "a")
    limited.add("a")
    resumes = LimitResumes(postgres_pool)
    await resumes.tick()

    limited.turn = "turn-2"
    limited.add("a")
    if not is_quota_back_first:
        await resumes.tick()
        assert limited.sent == []
    limited.used_up_until = None
    await resumes.tick()
    await resumes.tick()

    assert limited.sent == [("a", CONTINUE_MESSAGE)]
    assert _status_lines(postgres_pool) == []


async def test_threads_stopped_together_go_on_one_after_another(postgres_pool, limited):
    thread_ids = [f"thread-{number}" for number in range(MAX_RESUMES_PER_PASS + 1)]
    thread_owner(postgres_pool, *thread_ids)
    for thread_id in thread_ids:
        limited.add(thread_id)
    resumes = LimitResumes(postgres_pool)
    await resumes.tick()

    limited.used_up_until = None
    await resumes.tick()
    first_pass = len(limited.sent)
    await resumes.tick()

    assert first_pass == MAX_RESUMES_PER_PASS
    assert sorted(thread_id for thread_id, _ in limited.sent) == thread_ids


async def test_a_thread_the_engine_does_not_tell_about_is_asked_again_and_holds_none_back(postgres_pool, limited):
    for thread_id in ("rejected", "slow", "told"):
        thread_owner(postgres_pool, thread_id)
        limited.add(thread_id)
    limited.answers = {"rejected": engine.EngineRejected(400, "broken transcript"), "slow": None}
    resumes = LimitResumes(postgres_pool)

    await resumes.tick()
    assert waiting_thread_ids(postgres_pool) == {"told"}

    del limited.answers["slow"]
    await resumes.tick()
    assert waiting_thread_ids(postgres_pool) == {"slow", "told"}


@pytest.mark.parametrize("refusal", [SessionBusy("moving"), MergeUnderway()])
async def test_a_thread_that_is_busy_for_a_moment_goes_on_in_the_next_pass(postgres_pool, limited, refusal):
    thread_owner(postgres_pool, "a")
    limited.add("a")
    resumes = LimitResumes(postgres_pool)
    await resumes.tick()

    limited.used_up_until = None
    limited.send_error = refusal
    await resumes.tick()
    assert waiting_thread_ids(postgres_pool) == {"a"}

    limited.send_error = None
    await resumes.tick()
    assert limited.sent == [("a", CONTINUE_MESSAGE)]
