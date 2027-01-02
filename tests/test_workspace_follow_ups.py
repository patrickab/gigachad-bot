"""Tests of what follows a workspace's review and merge: telling the thread, fixing, landing again and waiting for it."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import datetime
import json
from pathlib import Path
import re
import time
from typing import Any
from uuid import UUID

from fastapi.testclient import TestClient
import psycopg
from psycopg import OperationalError
from psycopg.sql import SQL, Identifier
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
import pytest

from backend.identity import get_request_identity
from backend.routes import thread_workspace, tool_server
from lib.factory_client import factory_cli
from lib.factory_client.factory_cli import FactoryCallError
from lib.factory_client.factory_workspaces import WorkspaceFinding, WorkspaceReview
from lib.factory_client.generated_models import FindingAnswer, FindingRuling
from lib.foundation.background import BackgroundJobs
from lib.foundation.git import run_git
from lib.foundation.upstream import UpstreamUnavailable
from lib.model_access import genai_host
from lib.model_access.generated_models import CheapAnswer
from lib.previews import workspace_preview
from lib.threads import (
    engine,
    review_translations,
    thread_sends,
    thread_shell,
    thread_workspaces,
    workspace_follow_up_store,
    workspace_follow_ups,
    workspace_reviews,
)
from lib.threads.thread_owners import ThreadOwners, owner_of
from lib.threads.thread_ui_parts import ThreadUiParts
from lib.threads.workspace_reviews import DisputeUndecided, FixReport, NoReviewToAnswer, ReviewFix, ReviewRound
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.factory_workspaces import workspace_answer
from tests.support.genai_host import AUTHORIZED, genai_host_token_fixture  # noqa: F401
from tests.support.routes import request_identity, route_client
from tests.support.threads import (
    idle_all_threads_events_fixture,  # noqa: F401
    install_engine,
    repository_store_fixture,  # noqa: F401
    thread_summary,
)

pytestmark = pytest.mark.usefixtures("clean_database")

THREAD = "thread-1"
OTHER_THREAD = "thread-2"
SHARING_THREAD = "thread-1-shared"
TURN = "turn-1"
BRIEF = "The user wanted a form; plain HTML was deliberate."
GATE_FAILURE = "the gate pytest failed: fix the worktree, then land again\nE  assert {1} == {2}\n\nRerun only this: `pytest -k one`\n"
FINDINGS = ["src/a.py:3 high: loses the note", "src/b.py medium: typo", "src/c.py medium: name"]
TYPED_FINDINGS = [
    {
        "id": "f-one",
        "file": "src/a.py",
        "line": 3,
        "severity": "high",
        "claim": "loses the note\nwhen saved twice",
        "failing_scenario": "Save, then save again",
        "fix": "Keep the revision",
    },
    {
        "id": "f-two",
        "file": "src/b.py",
        "line": None,
        "severity": "medium",
        "claim": "typo",
        "failing_scenario": None,
        "fix": "Write `the`",
    },
]
FAILURE = "the reviewer ended without a valid verdict"
FIXED = engine.TurnOutcome("completed")


class FakeFactory:
    """The factory CLI over one open workspace per id.

    Reviews and landings run until `finish_review` and `fail_landing`; `conflict` belongs to the workspace of `THREAD`.
    """

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.reviews: list[dict[str, Any]] = []
        self.landings: list[dict[str, Any]] = []
        self.changelogs: list[dict[str, Any]] = []
        self.review_refusal: FactoryCallError | None = None
        self.is_still_approved = False
        self.changelog_refusal: FactoryCallError | None = None
        self.land_refusal: FactoryCallError | None = None
        self.open_refusal: FactoryCallError | None = None
        self.views: dict[str, dict[str, Any]] = {}
        self.conflict: dict[str, Any] | None = None
        self.unreadable_id: str | None = None
        self.forgotten_id: str | None = None
        self.reported: list[str] = []
        self.report_failure: FactoryCallError | None = None
        self.during_sync: Callable[[], Awaitable[None]] | None = None

    def view_of(self, workspace_id: str) -> dict[str, Any]:
        opened = workspace_answer(workspace_id, repo="/repo", path="/worktree")
        return self.views.setdefault(workspace_id, opened)

    async def call(self, action: str, params: dict[str, Any], origin: str | None = None) -> dict[str, Any]:
        self.calls.append(action)
        if action == "workspaces.targetMoved":
            if self.report_failure is not None:
                raise self.report_failure
            self.reported.append(params["target"])
            return params
        if action == "workspaces.open" and self.open_refusal is not None:
            raise self.open_refusal
        view = self.view_of(params["id"])
        if params["id"] == self.forgotten_id:
            raise FactoryCallError("not_found", f"No workspace {params['id']}")
        if params["id"] == self.unreadable_id:
            raise FactoryCallError("failed", "the record is broken")
        await asyncio.sleep(0)  # as a real call, lets the other driver run
        if action == "workspaces.review":
            if self.review_refusal is not None:
                raise self.review_refusal
            self.reviews.append(params)
            if self.is_still_approved:
                return dict(view)
            brief = {"brief": params["brief"]} if "brief" in params else {}
            view |= {"state": "reviewing", "review": {"state": "running"} | brief}
        elif action == "workspaces.land":
            if self.land_refusal is not None:
                raise self.land_refusal
            self.landings.append(params)
            view["state"] = "landing"
        elif action == "workspaces.changelog":
            if self.changelog_refusal is not None:
                raise self.changelog_refusal
            self.changelogs.append(params)
        elif action == "workspaces.sync":
            if self.during_sync is not None:
                await self.during_sync()
            return {"conflict": self.conflict}
        is_conflict_recorded = self.conflict is not None and view["state"] == "open" and params["id"] == f"ws-{THREAD}"
        return view | ({"state": "conflict", "conflict": self.conflict} if is_conflict_recorded else {})

    def finish_review(self, verdict: str = "changes", findings: list[str] = FINDINGS, thread_id: str = THREAD) -> None:
        view = self.view_of(f"ws-{thread_id}")
        assert view["state"] == "reviewing"
        view |= {"state": "open", "review": {"state": "done", "verdict": verdict, "findings": findings, "brief": BRIEF}}

    def finish_typed_review(
        self, typed_findings: list[dict[str, Any]], failure: str | None = None, earlier: list[dict[str, Any]] | None = None
    ) -> None:
        """As a factory that answers typed findings, what the reviewer said of the earlier ones and why a review failed."""
        self.finish_review(findings=[failure] if failure else ["not read"])
        answer = {"typedFindings": typed_findings, "failure": failure, "earlier": earlier or []}
        self.view_of(f"ws-{THREAD}")["review"] |= answer

    @property
    def landing_count(self) -> int:
        return self.calls.count("workspaces.land")

    def fail_landing(self, reason: str = "gates", detail: str = GATE_FAILURE) -> None:
        view = self.view_of(f"ws-{THREAD}")
        assert view["state"] == "landing"
        view |= {"state": "open", "lastLand": {"ok": False, "reason": reason, "detail": detail}}


USER_TURN = "user-turn"
QUEUED_TURN = "queued-turn"


class FakeEngine:
    """Threads that take everything they are told."""

    def __init__(self) -> None:
        self.status: engine.ThreadStatus = "idle"
        self.status_by_thread: dict[str, engine.ThreadStatus] = {}  # where it differs from `status`
        self.unreadable: dict[str, Exception] = {}  # by thread
        self.with_subagents: set[str] = set()
        self.subagents_failure: Exception | None = None
        self.commands: list[str] = []
        self.told: list[tuple[str, str]] = []  # (thread, the user's line)
        self.texts: list[str] = []
        self.keys: list[str | None] = []  # of every try to inject
        self.held_keys: set[str] = set()
        self.lost_answer: Exception | None = None  # raised after the text was taken
        self.added: list[str] = []  # context before a user's message
        self.messages: list[str] = []
        self.failure: Exception | None = None
        self.outcome: engine.TurnOutcome | None = None  # how the turn of the last injection ended, None while it runs
        self.stuck_thread: str | None = None
        self.stuck_call_started = asyncio.Event()
        self.user_outcome: engine.TurnOutcome | None = None  # how the turn of the user's message ended
        self.reading: set[str] = set()
        self.latest = TURN
        self.pending: list[engine.PendingMessage] = []
        self.queued_outcome: engine.TurnOutcome | None = None  # how the turn of a queued message ended, unknown when None

    async def threads_with_subagents(self) -> set[str]:
        if self.subagents_failure is not None:
            raise self.subagents_failure
        return self.with_subagents

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        if thread_id in self.unreadable:
            raise self.unreadable[thread_id]
        is_read_only = thread_id in self.reading
        return thread_summary(
            thread_id,
            title=f"work of {thread_id}",
            cwd="/repo" if is_read_only else "/worktree",
            status=self.status_by_thread.get(thread_id, self.status),
            is_read_only=is_read_only,
        )

    async def move_thread(self, thread_id: str, folder: Path, *, read_only: bool = False) -> engine.ThreadSummary:
        self.reading = self.reading | {thread_id} if read_only else self.reading - {thread_id}
        return await self.get_thread(thread_id)

    async def inject(
        self, thread_id: str, text: str, summary: str, outcome: str = "info", *, key: str | None = None
    ) -> str:
        self.keys.append(key)
        if thread_id == self.stuck_thread:
            self.stuck_call_started.set()
            await asyncio.Event().wait()
        if self.failure is not None:
            raise self.failure
        if key in self.held_keys:
            return self.latest
        if key is not None:
            self.held_keys.add(key)
        self.told.append((thread_id, summary))
        self.texts.append(text)
        if self.lost_answer is not None:
            raise self.lost_answer
        return TURN

    async def add_context(self, thread_id: str, text: str, summary: str, outcome: str = "info") -> None:
        self.added.append(text)

    async def send(self, thread_id: str, text: str, images: object = (), mode: engine.SendMode = "prompt") -> str:
        self.messages.append(text)
        return USER_TURN

    async def command(self, thread_id: str, name: str, args: str) -> None:
        self.commands.append(name)

    async def take_back_pending(self, thread_id: str, message_id: str) -> engine.TakenBackMessage:
        self.user_outcome = engine.TurnOutcome("interrupted")
        return engine.TakenBackMessage(text=self.messages.pop(), images=[])

    async def latest_turn(self, thread_id: str) -> str:
        return self.latest

    async def pending_messages(self, thread_id: str) -> list[engine.PendingMessage]:
        return self.pending

    async def turn_outcome(self, thread_id: str, turn_id: str) -> engine.TurnOutcome | None:
        if turn_id == QUEUED_TURN and self.queued_outcome is None:
            raise engine.ThreadNotFound(turn_id)
        if turn_id == QUEUED_TURN:
            return self.queued_outcome
        assert turn_id in (TURN, USER_TURN)
        await asyncio.sleep(0)
        return self.outcome if turn_id == TURN else self.user_outcome


@pytest.fixture
def pool(postgres_pool, monkeypatch):
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    monkeypatch.setattr(workspace_follow_ups, "_failed_steps", {})
    monkeypatch.setattr(workspace_reviews, "_translating", {})
    monkeypatch.setattr(workspace_reviews, "_failed_at", {})
    monkeypatch.setattr(genai_host, "ask_cheap_model", _no_cheap_model)
    return postgres_pool


async def _no_cheap_model(request: str, contract: str) -> CheapAnswer:
    raise UpstreamUnavailable("no model in tests")


@pytest.fixture
def factory(monkeypatch) -> FakeFactory:
    fake = FakeFactory()
    monkeypatch.setattr(factory_cli, "factory_call", fake.call)
    return fake


@pytest.fixture
def fake_engine(monkeypatch) -> FakeEngine:
    fake = FakeEngine()
    install_engine(monkeypatch, fake)
    return fake


@pytest.fixture
def client(pool, factory, fake_engine, monkeypatch):
    monkeypatch.setattr(workspace_preview, "status", lambda _workspace_id: None)
    monkeypatch.setattr(workspace_preview, "forget", lambda _workspace_id: None)
    user = create_user(pool)
    for thread_id in (THREAD, OTHER_THREAD):
        _bind_workspace(pool, user, thread_id)
    identity = request_identity(user_id=user)
    return route_client(thread_workspace.router, overrides={get_request_identity: identity})


@pytest.fixture
def agent_tools(pool, genai_host_token, monkeypatch) -> TestClient:
    """The tool server as an agent's thread calls it."""
    monkeypatch.setattr(tool_server, "get_postgres_pool", lambda: pool)
    tools = route_client(tool_server.router)
    tools.headers.update(AUTHORIZED)
    return tools


def _bind_workspace(pool: ConnectionPool, user: UUID, thread_id: str) -> None:
    ThreadOwners(pool, user).register(thread_id)
    with pool.connection() as connection:
        connection.execute(
            "INSERT INTO thread_workspaces (thread_id, workspace_id, is_opener, title, repo, branch, target)"
            " VALUES (%s, %s, true, 'work', '/repo', 'ws/work', 'master')",
            (thread_id, f"ws-{thread_id}"),
        )


def _at_work(thread_id: str, *, is_side_question: bool = False) -> dict[str, Any]:
    """The thread as `waits_for` names it."""
    return {"thread_id": thread_id, "title": f"work of {thread_id}", "is_side_question": is_side_question}


def _scheduled_merge(waits_for: list[dict[str, Any]]) -> dict[str, Any]:
    return {"kind": "merge", "attempt": None, "max_attempts": 2, "waits_for": waits_for}


def _share_workspace(pool: ConnectionPool, *, is_side_question: bool = False) -> str:
    """A fork or side question of `THREAD`, bound to its workspace."""
    owners = ThreadOwners(pool, owner_of(pool, THREAD))
    if is_side_question:
        owners.register_side_question(SHARING_THREAD, THREAD)
    else:
        owners.register(SHARING_THREAD)
    asyncio.run(thread_workspaces.bind_to_parent(pool, SHARING_THREAD, THREAD))
    return SHARING_THREAD


def _start_review(pool: ConnectionPool, thread_id: str = THREAD) -> int:
    return asyncio.run(thread_workspaces.start_review(pool, thread_id, BRIEF))


def _workspace(client, thread_id: str = THREAD) -> dict[str, Any]:
    return client.get(f"/api/threads/{thread_id}/workspace").json()["workspace"]


def _advance(pool, rounds: int = 1) -> None:
    for _ in range(rounds):
        asyncio.run(workspace_follow_ups.advance(pool))


def _advance_twice_at_once(pool) -> None:
    """Three rounds of two drivers advancing side by side."""

    async def drive() -> None:
        for _ in range(3):
            await asyncio.gather(*(workspace_follow_ups.advance(pool) for _ in range(2)))

    asyncio.run(drive())


def _notices(pool) -> list[Any]:
    return [part.content for part in ThreadUiParts(pool).parts(THREAD) if part.tool == thread_workspaces.NOTICE_TOOL]


def _store_raw(pool: ConnectionPool, column: str, stored: dict[str, Any]) -> None:
    with pool.connection() as connection:
        query = SQL("UPDATE thread_workspaces SET {} = %s WHERE thread_id = %s").format(Identifier(column))
        connection.execute(query, (Jsonb(stored), THREAD))


def _stored_raw(pool: ConnectionPool, column: str) -> dict[str, Any] | None:
    with pool.connection() as connection:
        query = SQL("SELECT {} FROM thread_workspaces WHERE thread_id = %s").format(Identifier(column))
        [(stored,)] = connection.execute(query, (THREAD,)).fetchall()
    return stored


def _let_review_run(factory: FakeFactory) -> None:
    factory.view_of(f"ws-{THREAD}")["state"] = "reviewing"


def _approve_review(factory: FakeFactory) -> None:
    _let_review_run(factory)
    factory.finish_review("approve", [])


def _fail_landing(factory: FakeFactory) -> None:
    factory.view_of(f"ws-{THREAD}")["state"] = "landing"
    factory.fail_landing()


def _land_without_a_free_slot(factory: FakeFactory) -> None:
    factory.view_of(f"ws-{THREAD}").update(state="landed", path=None)
    factory.open_refusal = FactoryCallError("busy", "no free pi-slot")


STORED_WAKE_CHOICE = {"wake_notes": "Then the table.", "wakes_in_new_worktree": True}
STORED_REVIEW = STORED_WAKE_CHOICE | {
    "kind": "review",
    "review_number": 2,
    "step": "reviewing",
    "is_merge_called_off": False,
}
STORED_MERGE = STORED_WAKE_CHOICE | {
    "kind": "fix",
    "fix_attempt": None,
    "step": "waiting",
    "turn": TURN,
    "skips_gates": False,
}
STORED_WAKE = STORED_WAKE_CHOICE | {"kind": "continue", "used_tries": None, "step": "landed"}
STORED_REQUEST = {"task": "Build the chart.", "step": "waiting", "used_tries": None}


@pytest.mark.parametrize(
    ("column", "stored", "arrange", "advanced"),
    [
        pytest.param("follow_up", STORED_REVIEW | {"step": "starting"}, _let_review_run, STORED_REVIEW, id="review"),
        pytest.param("follow_up", STORED_REVIEW, _approve_review, STORED_MERGE, id="approved-review"),
        pytest.param(
            "follow_up",
            STORED_MERGE | {"fix_attempt": 1, "step": "landing", "turn": USER_TURN, "skips_gates": True},
            _fail_landing,
            STORED_MERGE | {"fix_attempt": 2, "skips_gates": True},
            id="merge",
        ),
        pytest.param(
            "follow_up", STORED_WAKE | {"used_tries": 3}, _land_without_a_free_slot, STORED_WAKE | {"used_tries": 4}, id="wake"
        ),
        pytest.param(
            "worktree_request",
            STORED_REQUEST,
            _land_without_a_free_slot,
            STORED_REQUEST | {"used_tries": 1},
            id="worktree-request",
        ),
    ],
)
def test_a_stored_follow_up_is_read_advanced_and_written_back_in_the_same_form(
    client, pool, factory, fake_engine, column, stored, arrange, advanced
):
    _store_raw(pool, column, stored)
    arrange(factory)

    _advance(pool)

    assert _stored_raw(pool, column) == advanced


def test_a_landed_merge_is_stored_as_the_wake_of_its_agent(client, pool, factory, fake_engine):
    _store_raw(pool, "follow_up", STORED_MERGE | {"fix_attempt": 1, "step": "landing", "skips_gates": True})
    factory.view_of(f"ws-{THREAD}").update(state="landed", path=None)

    _workspace(client)

    assert _stored_raw(pool, "follow_up") == STORED_WAKE


def test_a_review_click_has_the_agent_start_it(client, pool, factory, fake_engine):
    response = client.post(f"/api/threads/{THREAD}/workspace/review")

    assert response.status_code == 200, response.text
    assert response.json()["workspace"]["state"] == "open"
    assert fake_engine.told == [(THREAD, "Review requested")]
    assert "`review_fix_merge` tool" in fake_engine.texts[0]
    assert (factory.reviews, workspace_follow_up_store.pending_follow_ups(pool)) == ([], {})


def test_a_review_click_is_refused_while_the_workspace_conflicts(client, factory, fake_engine):
    factory.view_of(f"ws-{THREAD}")["state"] = "conflict"

    response = client.post(f"/api/threads/{THREAD}/workspace/review")

    assert (response.status_code, fake_engine.told) == (409, [])
    assert "conflict" in response.json()["detail"]


def test_the_agent_gets_a_reviews_findings_once_it_ended(client, pool, factory, fake_engine):
    number = _start_review(pool)
    _advance(pool, rounds=2)
    told_while_reviewing = list(fake_engine.told)
    factory.finish_review()
    _advance(pool, rounds=2)

    assert (number, factory.reviews) == (1, [{"id": f"ws-{THREAD}", "brief": BRIEF}])
    assert told_while_reviewing == []
    assert fake_engine.told == [(THREAD, "Review 1 of 3: changes requested, 1 high, 2 medium")]
    assert all(finding in fake_engine.texts[0] for finding in FINDINGS)
    assert "call `review_fix_merge` again" in fake_engine.texts[0]
    assert workspace_follow_up_store.pending_follow_ups(pool) == {}


def test_the_agent_gets_each_typed_finding_whole_with_its_id(client, pool, factory, fake_engine):
    _start_review(pool)
    factory.finish_typed_review(TYPED_FINDINGS)
    _advance(pool)

    [text] = fake_engine.texts
    for finding in TYPED_FINDINGS:
        assert f"[{finding['id']}]" in text
        assert all(finding[part] in text for part in ("file", "severity", "claim", "failing_scenario", "fix") if finding[part])
    assert "src/a.py:3 " in text
    [shown] = workspace_reviews._rows(pool, f"ws-{THREAD}")
    assert shown["findings"] == [finding | {"unchanged": None} for finding in TYPED_FINDINGS]


@pytest.mark.parametrize("is_held", [False, True], ids=["to-merge", "merge-held"])
def test_a_failed_review_is_no_request_for_changes(client, pool, factory, fake_engine, is_held):
    fake_engine.outcome = FIXED
    _start_review(pool)
    if is_held:
        asyncio.run(thread_workspaces.hold_merge(pool, THREAD))
    factory.finish_typed_review([], FAILURE)
    _advance(pool, rounds=3)

    [text] = fake_engine.texts
    assert FAILURE in text
    assert "nothing was judged" in text
    assert ("again with the same brief" in text) is not is_held
    assert ("stays on hold" in text) is is_held
    assert "report_fixes" not in text
    [shown] = _workspace(client)["review_rounds"]
    assert (shown["state"], shown["failure"], shown["verdict"], shown["findings"]) == ("failed", FAILURE, None, [])
    assert (factory.landing_count, workspace_follow_up_store.pending_follow_ups(pool)) == (0, {})
    with pytest.raises(NoReviewToAnswer):
        _report(pool, {})


def _report(pool: ConnectionPool, answers: dict[str, str], must_fix: dict[str, bool] | None = None) -> None:
    """Answer the findings by their ids, each for the reason `why <answer>`, with the user's rulings *must_fix*."""
    findings = [
        FindingAnswer.model_validate({"finding": finding, "answer": answer, "reason": f"why {answer}"})
        for finding, answer in answers.items()
    ]
    rulings = [
        FindingRuling(finding=finding, must_fix=is_due, reason="The user said so")
        for finding, is_due in (must_fix or {}).items()
    ]
    report = FixReport(summary="Two fixed.", findings=findings, user_rulings=rulings)
    asyncio.run(thread_workspaces.report_fixes(pool, THREAD, report))


def _finish_with_dispute(pool: ConnectionPool, factory: FakeFactory) -> None:
    """Two reviews: the agent rejects the first one's rejecting finding, which the second keeps open."""
    _start_review(pool)
    factory.finish_typed_review(TYPED_FINDINGS)
    _advance(pool)
    _report(pool, {"f-one": "rejected", "f-two": "fixed"})
    _start_review(pool)
    said = [
        {"finding": "f-one", "is_settled": False, "reason": "The second save still drops it"},
        {"finding": "f-two", "is_settled": True, "reason": "Fixed"},
    ]
    factory.finish_typed_review([TYPED_FINDINGS[0]], earlier=said)
    _advance(pool)


def test_the_next_review_gets_the_findings_with_their_answers(client, pool, factory, fake_engine):
    _start_review(pool)
    factory.finish_typed_review(TYPED_FINDINGS)
    _advance(pool)
    _report(pool, {"f-one": "fixed", "f-two": "left_open"})
    _start_review(pool)
    factory.finish_typed_review([], FAILURE)
    _advance(pool)
    _start_review(pool)

    first, *later = factory.reviews
    answers = ("fixed", "left_open")
    expected = [
        {"finding": finding, "answer": answer, "reason": f"why {answer}", "ruling": None}
        for finding, answer in zip(TYPED_FINDINGS, answers, strict=True)
    ]
    assert "earlier" not in first
    # The failed review settled nothing
    assert [review["earlier"] for review in later] == [expected, expected]


def test_a_rejection_the_reviewer_does_not_accept_is_the_users(client, pool, factory, fake_engine):
    _finish_with_dispute(pool, factory)

    text = fake_engine.texts[-1]
    assert "did not accept that you rejected [f-one]: the user decides" in text
    assert "The second save still drops it" in text
    first, second = _workspace(client)["review_rounds"]
    assert [(shown["answer"], shown["is_disputed"]) for shown in first["findings"]] == [("rejected", False), ("fixed", False)]
    [disputed] = second["findings"]
    shown = (disputed["id"], disputed["answer"], disputed["kept_open_because"], disputed["is_disputed"], disputed["ruling"])
    assert shown == ("f-one", None, "The second save still drops it", True, None)

    _report(pool, {"f-one": "left_open"})
    with pytest.raises(DisputeUndecided, match="f-one"):
        _start_review(pool)
    assert (len(factory.reviews), workspace_follow_up_store.pending_follow_ups(pool)) == (2, {})


def test_a_rounds_translation_is_told_which_findings_were_carried_over(client, pool, factory, fake_engine, monkeypatch):
    told_ids = []

    async def translate(findings, repository, reviewed_tree, carried_over_ids):
        told_ids.append(carried_over_ids)
        raise UpstreamUnavailable("no model in tests")

    async def show_rounds() -> None:
        await workspace_reviews.shown_rounds(pool, f"ws-{THREAD}", Path(), None)
        await asyncio.gather(*workspace_reviews._translating.values())

    _finish_with_dispute(pool, factory)
    monkeypatch.setattr(review_translations, "translate", translate)
    asyncio.run(show_rounds())

    assert told_ids == [frozenset(), frozenset({"f-one", "f-two"})]


def test_a_finding_to_be_fixed_by_ruling_is_no_dispute_again(client, pool, factory, fake_engine):
    _finish_with_dispute(pool, factory)
    _report(pool, {"f-one": "rejected"}, must_fix={"f-one": True})
    _report(pool, {"f-one": "rejected"})  # a later report keeps the ruling
    _start_review(pool)
    said = [{"finding": "f-one", "is_settled": False, "reason": "Still there"}]
    factory.finish_typed_review([TYPED_FINDINGS[0]], earlier=said)
    _advance(pool)

    ruling = {"must_fix": True, "reason": "The user said so"}
    [told] = factory.reviews[-1]["earlier"]
    assert (told["answer"], told["ruling"]) == ("rejected", ruling)
    [shown] = _workspace(client)["review_rounds"][-1]["findings"]
    assert (shown["is_disputed"], shown["ruling"]) == (False, ruling)


def test_a_finding_the_user_waived_is_passed_on_as_decided_from_then_on(client, pool, factory, fake_engine):
    _finish_with_dispute(pool, factory)
    _report(pool, {"f-one": "rejected"}, must_fix={"f-one": False})
    _start_review(pool)
    factory.finish_typed_review([TYPED_FINDINGS[1] | {"id": "f-new"}])
    _advance(pool)
    asyncio.run(thread_sends.send(pool, THREAD, "go on"))
    _start_review(pool)

    waived = {
        "finding": TYPED_FINDINGS[0],
        "answer": "rejected",
        "reason": "why rejected",
        "ruling": {"must_fix": False, "reason": "The user said so"},
    }
    third, fourth = factory.reviews[2:]
    assert third["earlier"] == [waived]
    assert [told["finding"]["id"] for told in fourth["earlier"]] == ["f-one", "f-new"]
    assert fourth["earlier"][0] == waived


def test_a_finding_that_does_not_reject_is_no_dispute(client, pool, factory, fake_engine):
    _start_review(pool)
    factory.finish_typed_review(TYPED_FINDINGS[1:])
    _advance(pool)
    _report(pool, {"f-two": "rejected"})
    _start_review(pool)
    said = [{"finding": "f-two", "is_settled": False, "reason": "Still there"}]
    factory.finish_typed_review(TYPED_FINDINGS[1:], earlier=said)
    _advance(pool)

    assert "the user decides" not in fake_engine.texts[-1]
    assert _start_review(pool) == 3


@pytest.mark.parametrize(
    ("answers", "must_fix"),
    [
        ({"f-one": "fixed"}, {}),
        ({"f-one": "fixed", "f-two": "fixed", "f-old": "fixed"}, {}),
        ({"f-one": "fixed", "f-two": "fixed"}, {"f-old": True}),
    ],
    ids=["one-missing", "unknown-answered", "unknown-ruled"],
)
def test_a_report_that_does_not_fit_the_findings_is_refused_with_their_ids(client, pool, factory, fake_engine, answers, must_fix):
    _start_review(pool)
    factory.finish_typed_review(TYPED_FINDINGS)
    _advance(pool)
    with pytest.raises(NoReviewToAnswer, match="f-one, f-two"):
        _report(pool, answers, must_fix)


def test_a_review_that_keeps_failing_returns_to_the_user(client, pool, factory, fake_engine):
    for _ in range(3):
        _start_review(pool)
        factory.finish_typed_review([], FAILURE)
        _advance(pool)
    with pytest.raises(thread_workspaces.ReviewLimitReached):
        _start_review(pool)

    assert ["let them decide" in text for text in fake_engine.texts] == [False, False, True]


def _translated(request: str, summary: str) -> CheapAnswer:
    """The cheap model's answer that translates only the first finding of *request*."""
    [first_id, *_] = re.findall(r'<finding id="(.+?)">', request)
    translation = {"finding": first_id, "problem": "The lock leaks", "implications": ["Merges hang"]}
    answer = json.dumps({"summary": summary, "translations": [translation]})
    return CheapAnswer(text=answer, model="cheap-model", usd=0.002)


def test_every_review_stays_with_its_summary_and_what_the_agent_made_of_it(client, pool, factory, fake_engine, monkeypatch):
    requests: list[str] = []

    async def answer(request: str, contract: str) -> CheapAnswer:
        requests.append(request)
        return _translated(request, "One real bug." if FINDINGS[0] in request else "Fine now.")

    monkeypatch.setattr(genai_host, "ask_cheap_model", answer)
    with pytest.raises(NoReviewToAnswer):
        _report(pool, {"too-early": "fixed"})
    _start_review(pool)
    running = _workspace(client)["review_rounds"]
    factory.finish_review()
    factory.view_of(f"ws-{THREAD}")["review"]["reviewedTree"] = "tree-1"
    _advance(pool, rounds=2)
    finding_ids = [finding["id"] for finding in workspace_reviews._rows(pool, f"ws-{THREAD}")[0]["findings"]]
    _report(pool, dict(zip(finding_ids, ("fixed", "fixed", "rejected"), strict=True)))
    _start_review(pool)
    factory.finish_review("approve", FINDINGS[1:])
    _advance(pool, rounds=2)

    async def shown_twice() -> tuple[list[ReviewRound], list[ReviewRound]]:
        untranslated = await workspace_reviews.shown_rounds(pool, f"ws-{THREAD}", Path("/repo"), None)
        await asyncio.gather(*workspace_reviews._translating.values())
        return untranslated, await workspace_reviews.shown_rounds(pool, f"ws-{THREAD}", Path("/repo"), None)

    untranslated, (first, second) = asyncio.run(shown_twice())
    assert [(shown.summary, shown.is_summarizing) for shown in untranslated] == [(None, True), (None, True)]
    assert [found.claim for found in untranslated[0].findings] == ["loses the note", "typo", "name"]
    assert [(shown["number"], shown["state"]) for shown in running] == [(1, "running")]
    assert (first.verdict, first.summary, first.fix) == ("changes", "One real bug.", ReviewFix(summary="Two fixed."))
    assert [found.answer for found in first.findings] == ["fixed", "fixed", "rejected"]
    shortened = [(found.problem, found.implications) for found in first.findings]
    assert shortened == [("The lock leaks", ["Merges hang"]), (None, []), (None, [])]
    assert (second.verdict, second.summary, len(second.findings), second.fix) == ("approve", "Fine now.", 2, None)
    rows = workspace_reviews._rows(pool, f"ws-{THREAD}")
    assert [(row["reviewed_tree"], row["digest"]) for row in rows] == [("tree-1", None), (None, None)]
    [first_request] = [request for request in requests if FINDINGS[0] in request]
    stored = rows[0]["translation"]
    assert stored.pop("seconds") >= 0
    assert datetime.fromisoformat(stored.pop("at")).tzinfo is not None
    assert stored == {
        "answer": _translated(first_request, "One real bug.").text,
        "request": first_request,
        "contract": "finding_translation",
        "model": "cheap-model",
        "usd": 0.002,
    }


def test_the_browser_does_not_get_the_reviewed_tree(client, pool, factory, fake_engine):
    _start_review(pool)
    factory.finish_review(findings=[])
    factory.view_of(f"ws-{THREAD}")["review"]["reviewedTree"] = "tree-1"
    assert "tree-1" not in json.dumps(_workspace(client))


def test_a_review_from_before_rounds_were_recorded_gets_a_summary_too(pool, monkeypatch):
    requests: list[str] = []

    async def answer(request: str, contract: str) -> CheapAnswer:
        requests.append(request)
        return _translated(request, "One bug.")

    monkeypatch.setattr(genai_host, "ask_cheap_model", answer)
    latest = WorkspaceReview(state="done", verdict="changes", findings=[WorkspaceFinding.of_line(FINDINGS[0], 1, "")], has_brief=True)

    async def shown_twice() -> list[ReviewRound]:
        [first] = await workspace_reviews.shown_rounds(pool, "ws-before-rounds", Path("/repo"), latest)
        await asyncio.gather(*workspace_reviews._translating.values())
        return [first, *await workspace_reviews.shown_rounds(pool, "ws-before-rounds", Path("/repo"), latest)]

    first, second = asyncio.run(shown_twice())
    assert (first.summary, first.is_summarizing) == (None, True)
    assert (second.summary, second.findings[0].problem) == ("One bug.", "The lock leaks")
    assert len(requests) == 1


def test_a_conflict_found_at_the_reviews_end_is_told_with_its_result(client, pool, factory, fake_engine):
    _start_review(pool)
    factory.finish_review()
    factory.conflict = CONFLICT
    fake_engine.failure = engine.EngineUnreached("down")
    _advance(pool, rounds=2)
    fake_engine.failure = None
    _advance(pool, rounds=2)
    _follow(pool)

    [text] = fake_engine.texts
    assert text.startswith("This worktree conflicts with `master` in `README.md`.")
    assert all(finding in text for finding in FINDINGS)


def test_an_approved_review_merges_with_its_gates_once_the_agents_turn_completed(client, pool, factory, fake_engine):
    _start_review(pool)
    factory.finish_review("approve", FINDINGS[1:])
    _advance(pool, rounds=2)
    landings_during_the_turn = list(factory.landings)
    shown = _workspace(client)["follow_up"]
    fake_engine.outcome = FIXED
    _advance(pool)

    assert fake_engine.told == [(THREAD, "Review 1 of 3: approved, 2 medium")]
    assert "merge starts by itself" in fake_engine.texts[0]
    assert (landings_during_the_turn, shown) == ([], _scheduled_merge([]))
    assert factory.landings == [{"id": f"ws-{THREAD}"}]


def test_an_approval_whose_merge_was_held_merges_without_a_new_review(client, pool, factory, fake_engine):
    fake_engine.outcome = FIXED
    _start_review(pool)
    asyncio.run(thread_workspaces.hold_merge(pool, THREAD))
    factory.finish_review("approve", [])
    _advance(pool, rounds=2)
    factory.is_still_approved = True
    _start_review(pool)
    _advance(pool, rounds=3)

    assert "merge starts by itself" in fake_engine.texts[-1]
    assert factory.landing_count == 1


@pytest.mark.parametrize("is_told_first", [False, True], ids=["during-the-review", "after-its-result"])
def test_a_merge_held_for_the_user_does_not_follow(client, pool, factory, fake_engine, is_told_first):
    fake_engine.outcome = fake_engine.user_outcome = FIXED
    _start_review(pool)
    if is_told_first:
        fake_engine.status = "running"
        factory.finish_review("approve", [])
        _advance(pool, rounds=2)
    asyncio.run(thread_sends.send(pool, THREAD, "wait"))
    asyncio.run(thread_workspaces.hold_merge(pool, THREAD))
    fake_engine.status = "idle"
    if not is_told_first:
        factory.finish_review("approve", [])
    _advance(pool, rounds=3)

    assert fake_engine.messages == [f"wait\n\n{thread_sends.MERGE_FOLLOWS}"]
    assert len(fake_engine.told) == 1
    assert ("You held the merge" in fake_engine.texts[0]) is not is_told_first
    assert (factory.landings, workspace_follow_up_store.pending_follow_ups(pool)) == ([], {})
    with pytest.raises(thread_workspaces.NoMergePending):
        asyncio.run(thread_workspaces.hold_merge(pool, THREAD))


def test_a_held_merge_stays_on_hold_when_the_review_requests_changes(client, pool, factory, fake_engine):
    _start_review(pool)
    asyncio.run(thread_workspaces.hold_merge(pool, THREAD))
    factory.finish_review()
    _advance(pool)

    assert "stays on hold" in fake_engine.texts[0]
    assert "Fix the valid ones" not in fake_engine.texts[0]


def test_a_hold_lifted_during_the_review_lets_the_merge_follow(client, pool, factory, fake_engine):
    fake_engine.outcome = FIXED
    _start_review(pool)
    asyncio.run(thread_workspaces.hold_merge(pool, THREAD))
    asyncio.run(thread_workspaces.lift_hold(pool, THREAD))
    with pytest.raises(thread_workspaces.NoHeldMerge):
        asyncio.run(thread_workspaces.lift_hold(pool, THREAD))
    factory.finish_review("approve", [])
    _advance(pool, rounds=3)

    assert "merge starts by itself" in fake_engine.texts[0]
    assert factory.landing_count == 1


@pytest.mark.parametrize("is_lifted", [False, True], ids=["held", "lifted"])
def test_the_agent_is_told_what_a_hold_or_its_lifting_decided_last(client, pool, factory, fake_engine, is_lifted):
    """The change comes while the ended review's result is on its way to the agent."""
    fake_engine.outcome = FIXED
    _start_review(pool)
    if is_lifted:
        asyncio.run(thread_workspaces.hold_merge(pool, THREAD))
    change = thread_workspaces.lift_hold if is_lifted else thread_workspaces.hold_merge
    factory.view_of(f"ws-{THREAD}")["behind"] = 1
    factory.during_sync = lambda: change(pool, THREAD)
    factory.finish_review("approve", [])
    _advance(pool)
    factory.during_sync = None
    _advance(pool, rounds=2)

    assert ("merge starts by itself" in fake_engine.texts[0]) is is_lifted
    assert ("You held the merge" in fake_engine.texts[0]) is not is_lifted
    assert factory.landing_count == int(is_lifted)


def test_a_lifted_hold_keeps_the_count_of_reviews(client, pool, factory, fake_engine):
    _start_review(pool)
    asyncio.run(thread_workspaces.hold_merge(pool, THREAD))
    asyncio.run(thread_workspaces.lift_hold(pool, THREAD))
    factory.finish_review()
    _advance(pool)

    assert _start_review(pool) == 2


def test_a_hold_is_not_lifted_once_the_review_ended(client, pool, factory, fake_engine):
    fake_engine.outcome = FIXED
    _start_review(pool)
    asyncio.run(thread_workspaces.hold_merge(pool, THREAD))
    factory.finish_review("approve", [])
    _advance(pool, rounds=2)

    with pytest.raises(thread_workspaces.NoHeldMerge, match="without another review"):
        asyncio.run(thread_workspaces.lift_hold(pool, THREAD))
    assert factory.landing_count == 0


def test_a_question_during_the_review_leaves_merge_and_count_alone(client, pool, factory, fake_engine):
    fake_engine.outcome = fake_engine.user_outcome = FIXED
    _start_review(pool)
    factory.finish_review()
    _advance(pool)
    asyncio.run(thread_sends.send(pool, THREAD, "how far are you?"))
    second = _start_review(pool)
    asyncio.run(thread_sends.send(pool, THREAD, "is it running?"))
    factory.finish_review("approve", [])
    _advance(pool, rounds=2)

    assert second == 2
    assert fake_engine.messages == ["how far are you?", f"is it running?\n\n{thread_sends.MERGE_FOLLOWS}"]
    assert factory.landing_count == 1


def test_merge_now_skips_the_gates_also_after_a_fix(client, pool, factory, fake_engine):
    fake_engine.outcome = FIXED
    _click_merge(client)
    factory.fail_landing("conflict", "src/a.py")
    _advance(pool, rounds=3)

    assert factory.landings == [{"id": f"ws-{THREAD}", "skipGates": True}] * 2


@pytest.mark.parametrize("refusal", [None, FactoryCallError("invalid", "an older factory", None)])
def test_the_agents_changelog_entry_reaches_the_factory_and_never_blocks_the_merge(client, pool, factory, agent_tools, refusal):
    factory.changelog_refusal = refusal

    path = f"/api/internal/tools/threads/{THREAD}/workspace/merge"
    response = agent_tools.post(path, json={"changelog": "- A form"})

    assert response.status_code == 204, response.text
    assert factory.changelogs == ([] if refusal else [{"id": f"ws-{THREAD}", "text": "- A form"}])
    assert THREAD in workspace_follow_up_store.pending_follow_ups(pool)


def test_a_merge_click_waits_for_the_running_turn(client, pool, factory, fake_engine):
    fake_engine.status = "running"
    follow_up = _click_merge(client)["follow_up"]
    fake_engine.status, fake_engine.outcome = "idle", FIXED
    landings_during_the_turn = list(factory.landings)
    _advance(pool)

    assert (follow_up, landings_during_the_turn) == (_scheduled_merge([_at_work(THREAD)]), [])
    assert factory.landings == [{"id": f"ws-{THREAD}", "skipGates": True}]


def test_the_third_review_returns_to_the_user_whose_message_allows_new_ones(client, pool, factory, fake_engine):
    for _ in range(3):
        _start_review(pool)
        factory.finish_review()
        _advance(pool)
    with pytest.raises(thread_workspaces.ReviewLimitReached):
        _start_review(pool)

    assert ["call `review_fix_merge` again" in text for text in fake_engine.texts] == [True, True, False]
    assert "let them decide" in fake_engine.texts[2]
    assert len(factory.reviews) == 3

    asyncio.run(thread_sends.send(pool, THREAD, "go on"))

    assert _start_review(pool) == 1


def test_an_approval_that_still_holds_adds_no_round(client, pool, factory):
    _start_review(pool)
    factory.finish_review("approve", [])
    _advance(pool)
    before = _workspace(client)["review_rounds"]
    asyncio.run(workspace_follow_up_store.end_follow_up(pool, THREAD))
    factory.is_still_approved = True
    _start_review(pool)
    _advance(pool)

    after = _workspace(client)["review_rounds"]
    assert [(shown["number"], shown["verdict"], shown["ended_at"]) for shown in after] == [(1, "approve", before[0]["ended_at"])]


def test_a_refused_review_counts_for_nothing(client, pool, factory):
    factory.review_refusal = FactoryCallError("refused", "workspace has conflicts")
    with pytest.raises(FactoryCallError):
        _start_review(pool)
    pending = workspace_follow_up_store.pending_follow_ups(pool)
    factory.review_refusal = None

    assert (pending, _start_review(pool)) == ({}, 1)


@pytest.mark.parametrize(
    "failure",
    [
        engine.EngineUnreached("down"),
        engine.EngineRejected(409, "a turn is queued", "conflict"),
        engine.EngineRejected(503, "the engine is newer", "client_outdated"),
    ],
    ids=["down", "queued", "newer-engine"],
)
def test_a_result_the_engine_cannot_take_now_is_offered_again(client, pool, factory, fake_engine, failure):
    _start_review(pool)
    factory.finish_review()
    fake_engine.failure = failure
    _advance(pool, rounds=2)
    fake_engine.failure = None
    _advance(pool, rounds=2)

    assert (len(fake_engine.told), _notices(pool)) == (1, [])


NO_ANSWER = [engine.EngineUnavailable("connection closed"), engine.EngineBadResponse("no JSON")]


@pytest.mark.parametrize("failure", NO_ANSWER, ids=["unavailable", "unreadable"])
@pytest.mark.parametrize("is_taken", [True, False], ids=["taken", "not-taken"])
def test_a_result_without_an_answer_is_repeated_until_the_agent_has_it_once(
    client, pool, factory, fake_engine, monkeypatch, is_taken, failure
):
    monkeypatch.setattr(workspace_follow_ups, "POLL_SECONDS", 0)  # no pause between the tries
    fake_engine.outcome = FIXED
    _start_review(pool)
    factory.finish_review("approve", [])
    if is_taken:
        fake_engine.lost_answer = failure
        _advance(pool)
    fake_engine.failure = failure
    _advance(pool, rounds=3)
    fake_engine.failure = fake_engine.lost_answer = None
    _advance(pool, rounds=2)

    [key] = set(fake_engine.keys)
    assert key is not None
    assert (len(fake_engine.told), _notices(pool), factory.landing_count) == (1, [], 1)


def test_a_merge_held_while_the_result_is_repeated_does_not_follow(client, pool, factory, fake_engine, monkeypatch):
    monkeypatch.setattr(workspace_follow_ups, "POLL_SECONDS", 0)
    fake_engine.outcome = FIXED
    _start_review(pool)
    factory.finish_review("approve", [])
    fake_engine.lost_answer = engine.EngineUnavailable("connection closed")
    _advance(pool)
    asyncio.run(thread_workspaces.hold_merge(pool, THREAD))
    _advance(pool, rounds=2)

    assert (len(fake_engine.told), factory.landing_count) == (1, 0)
    assert workspace_follow_up_store.pending_follow_ups(pool) == {}


@pytest.mark.parametrize("status", ["idle", "running"])
def test_a_repeated_result_still_names_the_conflict(client, pool, factory, fake_engine, monkeypatch, status):
    monkeypatch.setattr(workspace_follow_ups, "POLL_SECONDS", 0)
    _start_review(pool)
    factory.finish_review()
    factory.conflict = CONFLICT
    fake_engine.failure = engine.EngineUnavailable("connection closed")
    _advance(pool, rounds=2)
    fake_engine.failure = None
    fake_engine.status = status
    _advance(pool)
    fake_engine.status = "idle"
    _follow(pool)

    [text] = fake_engine.texts
    assert text.startswith("This worktree conflicts with `master` in `README.md`.")


@pytest.mark.parametrize("is_second_answer_lost", [False, True])
def test_a_conflict_that_appears_between_two_tries_of_the_result_is_still_told(
    client, pool, factory, fake_engine, monkeypatch, is_second_answer_lost
):
    monkeypatch.setattr(workspace_follow_ups, "POLL_SECONDS", 0)
    _start_review(pool)
    factory.finish_review()
    fake_engine.lost_answer = engine.EngineUnavailable("connection closed")
    _advance(pool)
    fake_engine.lost_answer = None
    factory.conflict = CONFLICT
    if is_second_answer_lost:
        fake_engine.failure = engine.EngineUnavailable("connection closed")
        _advance(pool)
        fake_engine.failure = None
    _advance(pool)
    _follow(pool)

    assert any("conflicts with `master` in `README.md`" in text for text in fake_engine.texts)


def test_a_message_gets_through_while_a_running_turn_has_not_read_the_result(client, pool, factory, fake_engine):
    fake_engine.status = "running"
    fake_engine.stuck_thread = THREAD
    _start_review(pool)
    factory.finish_review()

    async def send_during_the_handover() -> None:
        handover = asyncio.create_task(workspace_follow_ups.advance(pool))
        async with asyncio.timeout(5):
            while not fake_engine.keys:
                await asyncio.sleep(0.01)
            await thread_sends.send(pool, THREAD, "one more thing")
        handover.cancel()
        await asyncio.wait([handover])

    asyncio.run(send_during_the_handover())

    assert len(fake_engine.messages) == 1


@pytest.mark.parametrize("failure", [engine.CapabilityUnsupported(409, "no injection", "injectContext")], ids=["refused"])
def test_a_result_that_may_not_be_offered_again_is_left_to_the_user(client, pool, factory, fake_engine, failure):
    _start_review(pool)
    factory.finish_review()
    fake_engine.failure = failure
    _advance(pool, rounds=2)
    fake_engine.failure = None
    _advance(pool, rounds=2)

    [notice] = _notices(pool)
    assert "no injection" in notice
    assert fake_engine.told == []
    assert workspace_follow_up_store.pending_follow_ups(pool) == {}


def test_a_refused_merge_whose_reason_holds_a_nul_is_told_and_ends(client, pool, factory, fake_engine):
    fake_engine.outcome = FIXED
    _start_review(pool)
    factory.finish_review("approve", [])
    _advance(pool, rounds=2)
    factory.fail_landing("failed", "update of master refused: README.md\0 conflicts in /repo")
    _advance(pool, rounds=2)

    [notice] = _notices(pool)
    assert "README.md" in notice
    assert workspace_follow_up_store.pending_follow_ups(pool) == {}


def test_a_step_that_keeps_failing_pauses_longer_and_is_still_taken(client, pool, factory, fake_engine, monkeypatch, caplog):
    _start_review(pool)
    _advance(pool)
    factory.finish_review()
    now_seconds = 0
    tries_at: list[int] = []
    read_workspace = thread_workspaces.reconciled_workspace_of

    async def broken(_pool: ConnectionPool, _thread_id: str) -> None:
        tries_at.append(now_seconds)
        raise OperationalError("the database is down")

    def advance_until(end_seconds: int) -> None:
        nonlocal now_seconds
        while now_seconds < end_seconds:
            asyncio.run(workspace_follow_ups.advance(pool))
            now_seconds += workspace_follow_ups.POLL_SECONDS

    monkeypatch.setattr(workspace_follow_ups.time, "monotonic", lambda: now_seconds)
    monkeypatch.setattr(thread_workspaces, "reconciled_workspace_of", broken)
    advance_until(200)
    monkeypatch.setattr(thread_workspaces, "reconciled_workspace_of", read_workspace)
    advance_until(300)

    assert tries_at == [0, 4, 12, 28, 60, 120, 180]
    assert len([record for record in caplog.records if record.exc_info]) == 1
    assert len(fake_engine.told) == 1
    assert workspace_follow_up_store.pending_follow_ups(pool) == {}


def test_a_stuck_step_is_told_once_until_a_step_succeeds(client, pool, factory, fake_engine, monkeypatch):
    now_seconds = 0
    tries_at: list[int] = []
    read_workspace = thread_workspaces.reconciled_workspace_of

    async def broken(_pool: ConnectionPool, _thread_id: str) -> None:
        tries_at.append(now_seconds)
        raise OperationalError("the database is down")

    def advance_for(seconds: int, reading: Callable[..., Any]) -> None:
        nonlocal now_seconds
        monkeypatch.setattr(thread_workspaces, "reconciled_workspace_of", reading)
        end_seconds = now_seconds + seconds
        while now_seconds < end_seconds:
            asyncio.run(workspace_follow_ups.advance(pool))
            now_seconds += workspace_follow_ups.POLL_SECONDS

    monkeypatch.setattr(workspace_follow_ups.time, "monotonic", lambda: now_seconds)
    _start_review(pool)
    _let_review_run(factory)
    advance_for(900, broken)
    [notice] = _notices(pool)
    assert "The review is stuck" in notice
    assert "the database is down" in notice
    assert tries_at[-3:] == [240, 540, 840]

    # The review still runs: the step succeeds without moving the follow-up on.
    advance_for(300, read_workspace)
    advance_for(900, broken)
    assert len(_notices(pool)) == 2


def test_two_workers_tell_a_stuck_step_once(client, pool, factory, fake_engine, monkeypatch):
    now_seconds = 0
    workers: list[dict[str, Any]] = [{}, {}]

    async def broken(_pool: ConnectionPool, _thread_id: str) -> None:
        raise OperationalError("the database is down")

    monkeypatch.setattr(workspace_follow_ups.time, "monotonic", lambda: now_seconds)
    _start_review(pool)
    _let_review_run(factory)
    monkeypatch.setattr(thread_workspaces, "reconciled_workspace_of", broken)
    while now_seconds < 900:
        for failed_steps in workers:
            monkeypatch.setattr(workspace_follow_ups, "_failed_steps", failed_steps)
            _advance(pool)
        now_seconds += workspace_follow_ups.POLL_SECONDS

    failure_counts = [failed_steps[THREAD].failure_count for failed_steps in workers]
    assert min(failure_counts) >= workspace_follow_ups.STUCK_AFTER_FAILURES
    assert len(_notices(pool)) == 1


@pytest.mark.parametrize("waiting", ["worktree request", "merge", "review result"])
def test_an_engine_that_stays_down_is_told_as_stuck(client, pool, factory, fake_engine, monkeypatch, waiting):
    now_seconds = 0

    async def down(*_args: object) -> None:
        raise engine.EngineUnavailable("the engine is down")

    monkeypatch.setattr(workspace_follow_ups.time, "monotonic", lambda: now_seconds)
    if waiting == "merge":
        asyncio.run(thread_workspaces.merge_now(pool, THREAD))
        monkeypatch.setattr(engine, "turn_outcome", down)
    elif waiting == "review result":
        _start_review(pool)
        factory.finish_review()
        fake_engine.failure = engine.EngineUnavailable("the engine is down")
    else:
        request = workspace_follow_up_store.WorktreeRequest(task="add a form")
        workspace_follow_up_store.store_worktree_request(pool, THREAD, request)
        monkeypatch.setattr(engine, "get_thread", down)
    while now_seconds < 900:
        _advance(pool)
        now_seconds += workspace_follow_ups.POLL_SECONDS

    [notice] = _notices(pool)
    assert "is stuck" in notice
    assert "the engine is down" in notice


def test_a_merge_called_off_during_its_last_failing_try_is_not_told_as_stuck(client, pool, factory, fake_engine, monkeypatch):
    now_seconds = 0
    try_count = 0

    async def called_off_at_the_last_try(*_args: object) -> None:
        nonlocal try_count
        try_count += 1
        if try_count == workspace_follow_ups.STUCK_AFTER_FAILURES:
            assert workspace_follow_up_store.call_off_merge(pool, THREAD)
        raise engine.EngineUnavailable("the engine is down")

    monkeypatch.setattr(workspace_follow_ups.time, "monotonic", lambda: now_seconds)
    asyncio.run(thread_workspaces.merge_now(pool, THREAD))
    monkeypatch.setattr(engine, "turn_outcome", called_off_at_the_last_try)
    while now_seconds < 900:
        _advance(pool)
        now_seconds += workspace_follow_ups.POLL_SECONDS

    assert try_count == workspace_follow_ups.STUCK_AFTER_FAILURES
    assert _notices(pool) == []


def test_two_drivers_tell_a_result_once(client, pool, factory, fake_engine):
    _start_review(pool)
    factory.finish_review()

    _advance_twice_at_once(pool)

    assert len(fake_engine.told) == 1


def test_a_stuck_thread_holds_back_no_other_workspace(client, pool, factory, fake_engine, monkeypatch):
    monkeypatch.setattr(workspace_follow_ups, "POLL_SECONDS", 0.01)
    fake_engine.stuck_thread = THREAD
    for thread_id in (THREAD, OTHER_THREAD):
        _start_review(pool, thread_id)
        factory.finish_review(thread_id=thread_id)

    async def drive_until_the_other_is_done() -> None:
        jobs = BackgroundJobs()
        jobs.start("workspace-follow-ups", workspace_follow_ups.carry_on_forever(pool))
        async with asyncio.timeout(10):
            while OTHER_THREAD in await asyncio.to_thread(workspace_follow_up_store.pending_follow_ups, pool):
                await asyncio.sleep(0.01)
        await jobs.stop()

    asyncio.run(drive_until_the_other_is_done())

    assert [thread_id for thread_id, _ in fake_engine.told] == [OTHER_THREAD]


async def _longest_pause_of_the_loop(until: asyncio.Task[None]) -> float:
    longest_pause_seconds = 0.0
    while not until.done():
        before = time.monotonic()
        await asyncio.sleep(0.01)
        longest_pause_seconds = max(longest_pause_seconds, time.monotonic() - before)
    return longest_pause_seconds


def test_more_follow_ups_than_pool_connections_block_neither_the_loop_nor_the_pool(pool, factory, fake_engine, monkeypatch):
    pool_timeout_seconds = 3.0
    monkeypatch.setattr(pool, "timeout", pool_timeout_seconds)
    user = create_user(pool)
    thread_ids = [f"thread-{index}" for index in range(pool.max_size * 3)]
    for thread_id in thread_ids:
        _bind_workspace(pool, user, thread_id)

    async def round_with_every_telling_at_work() -> float:
        for thread_id in thread_ids:
            await thread_workspaces.start_review(pool, thread_id, BRIEF)
            factory.finish_review(thread_id=thread_id)
        every_telling_is_at_work = asyncio.Barrier(len(thread_ids) + 1)
        tellings_may_end = asyncio.Event()

        async def slow_inject(*_args: object, **_options: object) -> str:
            await every_telling_is_at_work.wait()
            await tellings_may_end.wait()
            return TURN

        monkeypatch.setattr(engine, "inject", slow_inject)
        driver_round = asyncio.create_task(workspace_follow_ups.advance(pool))
        pause = asyncio.create_task(_longest_pause_of_the_loop(driver_round))
        async with asyncio.timeout(20):
            await every_telling_is_at_work.wait()
            free_connections = [await asyncio.to_thread(pool.getconn) for _ in range(pool.max_size - 1)]
            for connection in free_connections:
                pool.putconn(connection)
            tellings_may_end.set()
            await driver_round
            return await pause

    longest_pause_seconds = asyncio.run(round_with_every_telling_at_work())

    assert longest_pause_seconds < pool_timeout_seconds
    assert workspace_follow_up_store.pending_follow_ups(pool) == {}


def test_another_worker_takes_a_claimed_step_for_dead_only_once_its_worker_is(
    client, pool, factory, fake_engine, database_url
):
    fake_engine.stuck_thread = THREAD
    _start_review(pool)
    factory.finish_review()

    async def told_while_and_after_the_first_worker_lives(other_worker_pool: ConnectionPool) -> tuple[int, int]:
        first_worker = asyncio.create_task(workspace_follow_ups.advance(pool))
        async with asyncio.timeout(10):
            await fake_engine.stuck_call_started.wait()
        fake_engine.stuck_thread = None
        await workspace_follow_ups.advance(other_worker_pool)
        told_while_alive = len(fake_engine.told)
        first_worker.cancel()
        await asyncio.wait([first_worker])
        await workspace_follow_ups.advance(other_worker_pool)
        return told_while_alive, len(fake_engine.told)

    with ConnectionPool(database_url, min_size=1, max_size=2) as other_worker_pool:
        assert asyncio.run(told_while_and_after_the_first_worker_lives(other_worker_pool)) == (0, 1)
    assert _notices(pool) == []


def test_a_cancelled_wait_for_the_lock_leaves_it_free(pool, database_url):
    async def cancel_while_acquiring(own_pool: ConnectionPool) -> None:
        async def hold() -> None:
            async with workspace_follow_up_store.follow_up_lock(own_pool, THREAD):
                pytest.fail("The lock was taken without a connection")

        only_connection = own_pool.getconn()
        holding = asyncio.create_task(hold())
        async with asyncio.timeout(10):
            while not own_pool.get_stats().get("requests_waiting"):
                await asyncio.sleep(0.01)
        holding.cancel()
        await asyncio.sleep(0)
        own_pool.putconn(only_connection)
        await asyncio.wait([holding])
        async with workspace_follow_up_store.follow_up_lock(pool, THREAD) as is_locked:
            assert is_locked

    with ConnectionPool(database_url, min_size=1, max_size=1) as own_pool:
        asyncio.run(cancel_while_acquiring(own_pool))


def test_locks_freed_by_a_broken_connection_are_taken_again(pool, database_url):
    async def is_still_locked_after_the_connection_broke(own_pool: ConnectionPool) -> bool:
        async with workspace_follow_up_store.follow_up_lock(own_pool, THREAD):
            with pool.connection() as connection:
                connection.execute("SELECT pg_terminate_backend(%s, 10000)", (lock_backend_pid,))
            # The first use of the broken connection fails, the next one replaces it.
            with pytest.raises(OperationalError):
                async with workspace_follow_up_store.follow_up_lock(own_pool, OTHER_THREAD):
                    pass
            another_lock = workspace_follow_up_store.follow_up_lock(pool, THREAD)
            async with workspace_follow_up_store.follow_up_lock(own_pool, OTHER_THREAD), another_lock as is_locked_by_another:
                return not is_locked_by_another

    with ConnectionPool(database_url, min_size=1, max_size=1) as own_pool:
        # The pool's only connection, so the locks are taken on it.
        with own_pool.connection() as connection:
            lock_backend_pid = connection.info.backend_pid
        assert asyncio.run(is_still_locked_after_the_connection_broke(own_pool))


@pytest.mark.parametrize(
    ("step", "state", "pending_step", "told_count", "notice_count"),
    [("telling", "open", None, 1, 0), ("starting", "open", None, 0, 1), ("starting", "reviewing", "reviewing", 0, 0)],
    ids=["telling", "starting", "review-started"],
)
def test_only_telling_the_result_is_repeated_of_the_review_steps_a_worker_died_in(
    client, pool, factory, fake_engine, step, state, pending_step, told_count, notice_count
):
    _start_review(pool)
    factory.finish_review()
    factory.view_of(f"ws-{THREAD}")["state"] = state
    assert asyncio.run(workspace_follow_up_store.move_follow_up(pool, THREAD, "reviewing", step))

    _advance(pool, rounds=2)

    pending = workspace_follow_up_store.pending_follow_ups(pool).get(THREAD)
    assert (len(fake_engine.told), len(factory.reviews), len(_notices(pool))) == (told_count, 1, notice_count)
    assert (pending and pending.step) == pending_step


def _recorded_rounds(pool) -> list[tuple[int, bool, str | None]]:
    with pool.connection() as connection:
        return connection.execute("SELECT number, ended_at IS NOT NULL, verdict FROM workspace_reviews ORDER BY number").fetchall()


@pytest.mark.parametrize("is_recorded", [True, False])
def test_a_review_whose_worker_died_while_it_started_has_one_round(client, pool, factory, fake_engine, is_recorded):
    _start_review(pool)
    if not is_recorded:
        with pool.connection() as connection:
            connection.execute("DELETE FROM workspace_reviews")
    assert asyncio.run(workspace_follow_up_store.move_follow_up(pool, THREAD, "reviewing", "starting"))

    _advance(pool, rounds=1)

    assert _recorded_rounds(pool) == [(1, False, None)]


def test_a_review_ends_only_the_latest_round(client, pool, factory, fake_engine):
    workspace_reviews.record_start(pool, f"ws-{THREAD}", THREAD)
    workspace_reviews.record_start(pool, f"ws-{THREAD}", THREAD)

    workspace_reviews.record_end(pool, f"ws-{THREAD}", None)

    assert _recorded_rounds(pool) == [(1, False, None), (2, True, None)]


def test_a_preview_leaves_a_foreign_threads_follow_up_alone(client, pool, factory, fake_engine, monkeypatch, tmp_path: Path):
    _start_review(pool)
    factory.finish_review()
    calls_before = list(factory.calls)
    own_threads = tmp_path / "own-threads.json"
    own_threads.write_text(json.dumps([OTHER_THREAD]))
    monkeypatch.setenv("GIGACHAD_OWN_THREADS_FILE", str(own_threads))

    _advance(pool, rounds=2)

    assert (fake_engine.told, factory.calls) == ([], calls_before)
    assert workspace_follow_up_store.pending_follow_ups(pool)[THREAD].step == "reviewing"


@pytest.mark.parametrize("action", ["review", "land"])
def test_review_and_merge_are_refused_while_a_merge_is_scheduled(client, pool, factory, action):
    with pool.connection() as connection:
        connection.execute("INSERT INTO agent_threads (thread_id, user_id) SELECT 'fork', user_id FROM agent_threads LIMIT 1")
    asyncio.run(thread_workspaces.bind_to_parent(pool, "fork", THREAD))
    asyncio.run(thread_workspaces.merge_now(pool, THREAD))

    for thread_id in (THREAD, "fork"):
        response = client.post(f"/api/threads/{thread_id}/workspace/{action}")
        assert response.status_code == 409
        assert "busy" in response.json()["detail"]
    assert set(factory.calls) == {"workspaces.get"}


def test_a_scheduled_merge_lands_once_its_turn_completed(client, pool, factory, fake_engine):
    fake_engine.status = "running"
    asyncio.run(thread_workspaces.merge_now(pool, THREAD))
    _advance(pool)
    shown = _workspace(client)["follow_up"]
    fake_engine.outcome = FIXED
    _advance(pool)
    landings_while_running = factory.landing_count
    fake_engine.status = "idle"
    _advance(pool)

    assert shown == _scheduled_merge([_at_work(THREAD)])
    assert (landings_while_running, factory.landing_count) == (0, 1)
    assert _workspace(client)["state"] == "landing"


def test_a_scheduled_merge_that_fails_goes_to_the_agent(client, pool, factory, fake_engine):
    fake_engine.outcome = FIXED
    asyncio.run(thread_workspaces.merge_now(pool, THREAD))
    _advance(pool)
    factory.fail_landing()
    _advance(pool, rounds=2)

    assert fake_engine.told == [(THREAD, "Merge failed, a fix is requested")]
    assert factory.landing_count == 2


def test_a_scheduled_merge_is_called_off_with_its_turn(client, pool, factory, fake_engine):
    fake_engine.outcome = engine.TurnOutcome("interrupted")
    asyncio.run(thread_workspaces.merge_now(pool, THREAD))
    _advance(pool, rounds=2)

    [notice] = _notices(pool)
    assert "interrupted" in notice
    assert (factory.landing_count, workspace_follow_up_store.pending_follow_ups(pool)) == (0, {})


def test_a_scheduled_merge_waits_for_the_answer_to_a_message(client, pool, factory, fake_engine):
    fake_engine.outcome = FIXED
    asyncio.run(thread_workspaces.merge_now(pool, THREAD))
    asyncio.run(thread_sends.send(pool, THREAD, "what merges?", mode="steer"))
    _advance(pool, rounds=2)
    landings_before_the_answer = factory.landing_count
    fake_engine.user_outcome = FIXED
    _advance(pool)

    assert (landings_before_the_answer, factory.landing_count) == (0, 1)
    asyncio.run(thread_sends.send(pool, THREAD, "thanks"))
    assert fake_engine.reading == {THREAD}
    assert workspace_follow_up_store.pending_follow_ups(pool)[THREAD].step == "landing"


def test_a_scheduled_merge_outlives_a_follow_up_taken_back(client, pool, factory, fake_engine):
    fake_engine.status = "running"
    asyncio.run(thread_workspaces.merge_now(pool, THREAD))
    asyncio.run(thread_sends.send(pool, THREAD, "and the docs", mode="followUp"))
    taken = asyncio.run(thread_sends.take_back(pool, THREAD, "p1"))
    _advance(pool)
    landings_while_the_turn_runs = factory.landing_count
    fake_engine.status, fake_engine.outcome = "idle", FIXED
    _advance(pool, rounds=2)

    assert taken.text == "and the docs"
    assert (landings_while_the_turn_runs, factory.landing_count) == (0, 1)
    assert not any("called off" in str(notice) for notice in _notices(pool))


@pytest.mark.parametrize("skill_block", [None, "<skill name=\"s\">\nends with\n</skill>\n\nmore\n</skill>"], ids=["plain", "skill"])
def test_shell_output_of_a_message_taken_back_goes_with_the_next_one(client, pool, fake_engine, monkeypatch, skill_block):
    async def expanded(text: str) -> tuple[str | None, str]:
        return skill_block, text

    monkeypatch.setattr(thread_sends, "_expanded_skill", expanded)
    fake_engine.status = "running"
    asyncio.run(thread_workspaces.merge_now(pool, THREAD))
    ui_parts = ThreadUiParts(pool)
    # One output looks like a block's end.
    for output in ("a\n```\n\nb", "same", "same"):
        ui_parts.add(THREAD, thread_shell.shell_part("cmd", thread_shell.ShellRun(output, 0, False), is_context=True))
    ui_parts.add(THREAD, thread_shell.shell_part("cmd", thread_shell.ShellRun("same", 0, False), is_context=False))
    asyncio.run(thread_sends.send(pool, THREAD, "look", mode="steer"))
    [sent] = fake_engine.messages
    pending_before = ui_parts.take_pending_context(THREAD)
    shown = thread_sends.typed_text(sent)
    taken = asyncio.run(thread_sends.take_back(pool, THREAD, "p1"))
    restored = ui_parts.take_pending_context(THREAD)

    typed = "look" if skill_block is None else f"{skill_block}\n\nlook"
    assert (sent.count("Ran `cmd`"), pending_before) == (3, [])
    assert shown == taken.text == typed
    assert [part.content["output"] for part in restored] == ["a\n```\n\nb", "same", "same"]
    assert all(part.content["context"] for part in restored)


def test_a_message_taken_back_keeps_its_text_when_the_database_fails_after_it(client, pool, fake_engine, monkeypatch):
    def fail(*_args: object) -> None:
        raise psycopg.OperationalError("connection lost")

    async def fail_to_resume(*_args: object) -> None:
        fail()

    ThreadUiParts(pool).add(THREAD, thread_shell.shell_part("cmd", thread_shell.ShellRun("out", 0, False), is_context=True))
    fake_engine.status = "running"
    asyncio.run(thread_sends.send(pool, THREAD, "look", mode="steer"))
    monkeypatch.setattr(ThreadUiParts, "restore_pending_context", fail)
    monkeypatch.setattr(workspace_follow_up_store, "resume_merge", fail_to_resume)

    assert asyncio.run(thread_sends.take_back(pool, THREAD, "p1")).text == "look"


@pytest.mark.parametrize("is_steered", [False, True], ids=["follow-up-taken-back", "steer-sent"])
@pytest.mark.parametrize(
    ("queued_outcome", "landing_count"),
    [(engine.TurnOutcome("interrupted"), 0), (engine.TurnOutcome("failed"), 0), (FIXED, 1), (None, 1)],
    ids=["stopped", "failed", "completed", "no-turn"],
)
def test_a_scheduled_merge_heeds_the_turn_of_a_message_still_queued(
    client, pool, factory, fake_engine, monkeypatch, is_steered, queued_outcome, landing_count
):
    async def send_to_the_running_turn(*_args: object) -> str:
        return TURN

    fake_engine.status = "running"
    asyncio.run(thread_workspaces.merge_now(pool, THREAD))
    asyncio.run(thread_sends.send(pool, THREAD, "first", mode="followUp"))
    if is_steered:
        monkeypatch.setattr(engine, "send", send_to_the_running_turn)
        asyncio.run(thread_sends.send(pool, THREAD, "now", mode="steer"))
    else:
        asyncio.run(thread_sends.send(pool, THREAD, "second", mode="followUp"))
        asyncio.run(thread_sends.take_back(pool, THREAD, "p2"))
    fake_engine.status, fake_engine.outcome = "idle", FIXED
    fake_engine.pending = [engine.PendingMessage(id="p1", delivery="queue", text="first", at="2026-11-19T10:06:00Z")]
    _advance(pool)
    landings_before_the_queued_turn = factory.landing_count
    fake_engine.pending, fake_engine.latest, fake_engine.queued_outcome = [], QUEUED_TURN, queued_outcome
    _advance(pool, rounds=2)

    assert (landings_before_the_queued_turn, factory.landing_count) == (0, landing_count)
    assert any("called off" in str(notice) for notice in _notices(pool)) is (landing_count == 0)


def test_no_merge_starts_under_the_turn_of_a_message_sent_while_it_was_about_to(client, pool, factory, fake_engine, monkeypatch):
    fake_engine.outcome = FIXED
    asyncio.run(thread_workspaces.merge_now(pool, THREAD))
    get_thread = fake_engine.get_thread

    async def message_then_stale_idle(thread_id: str) -> engine.ThreadSummary:
        idle = await get_thread(thread_id)
        monkeypatch.setattr(engine, "get_thread", get_thread)
        await thread_sends.send(pool, THREAD, "one question")
        return idle

    monkeypatch.setattr(engine, "get_thread", message_then_stale_idle)
    _advance(pool)
    pending = workspace_follow_up_store.pending_follow_ups(pool)[THREAD]

    assert (factory.landing_count, pending.step, pending.turn) == (0, "waiting", USER_TURN)


def test_a_merge_shows_as_pending_while_a_message_is_sent(client, pool, factory, fake_engine):
    asyncio.run(thread_workspaces.merge_now(pool, THREAD))
    asyncio.run(thread_workspaces.pause_merge(pool, THREAD))

    assert _workspace(client)["follow_up"] == _scheduled_merge([])


def test_a_merge_whose_worker_died_during_a_message_ends_with_a_notice_and_can_be_started_again(
    client, pool, factory, fake_engine
):
    asyncio.run(thread_workspaces.merge_now(pool, THREAD))
    asyncio.run(thread_workspaces.pause_merge(pool, THREAD))
    _advance(pool, rounds=2)
    [notice] = _notices(pool)
    landings_before_the_click = factory.landing_count

    assert "start the merge again" in str(notice)
    assert (landings_before_the_click, fake_engine.messages, fake_engine.told) == (0, [], [])
    assert workspace_follow_up_store.pending_follow_ups(pool) == {}
    assert _click_merge(client)["state"] == "landing"
    assert factory.landing_count == 1


@pytest.mark.parametrize("engine_call", ["send", "take_back_pending"])
def test_a_round_leaves_a_merge_alone_while_a_message_is_sent_or_taken_back(
    client, pool, factory, fake_engine, monkeypatch, database_url, engine_call
):
    fake_engine.status = "running"
    asyncio.run(thread_workspaces.merge_now(pool, THREAD))
    asyncio.run(thread_sends.send(pool, THREAD, "first", mode="followUp"))
    steps_after_the_round: list[str] = []
    answer = getattr(fake_engine, engine_call)

    async def answer_after_a_round_of_another_worker(*args: object) -> object:
        with ConnectionPool(database_url, min_size=1, max_size=2) as other_worker_pool:
            await workspace_follow_ups.advance(other_worker_pool)
        pending = workspace_follow_up_store.pending_follow_ups(pool).get(THREAD)
        steps_after_the_round.append("ended" if pending is None else pending.step)
        return await answer(*args)

    monkeypatch.setattr(engine, engine_call, answer_after_a_round_of_another_worker)
    if engine_call == "send":
        asyncio.run(thread_sends.send(pool, THREAD, "second", mode="followUp"))
    else:
        asyncio.run(thread_sends.take_back(pool, THREAD, "p1"))

    assert (steps_after_the_round, _notices(pool)) == (["answering"], [])
    assert workspace_follow_up_store.pending_follow_ups(pool)[THREAD].step == "waiting"


def test_a_merge_resumed_just_before_the_round_judges_it_goes_on(client, pool, factory, fake_engine, monkeypatch):
    asyncio.run(thread_workspaces.merge_now(pool, THREAD))
    asyncio.run(thread_workspaces.pause_merge(pool, THREAD))
    continuation_lock = workspace_follow_up_store.continuation_lock

    @asynccontextmanager
    async def lock_freed_by_a_finished_send(own_pool: ConnectionPool, thread_id: str) -> AsyncIterator[bool]:
        await workspace_follow_up_store.resume_merge(own_pool, thread_id, USER_TURN)
        async with continuation_lock(own_pool, thread_id) as is_locked:
            yield is_locked

    monkeypatch.setattr(workspace_follow_up_store, "continuation_lock", lock_freed_by_a_finished_send)
    _advance(pool)

    assert _notices(pool) == []
    assert workspace_follow_up_store.pending_follow_ups(pool)[THREAD].step == "waiting"


def test_a_take_back_refused_by_a_send_at_work_changes_nothing(client, pool, factory, fake_engine, monkeypatch):
    async def take_back_during_a_send() -> None:
        async with workspace_follow_up_store.continuation_lock(pool, THREAD):
            await thread_sends.take_back(pool, THREAD, "p1")

    monkeypatch.setattr(workspace_follow_up_store, "CONTINUATION_WAIT_SECONDS", 0)
    fake_engine.status = "running"
    asyncio.run(thread_workspaces.merge_now(pool, THREAD))
    asyncio.run(thread_sends.send(pool, THREAD, "first", mode="followUp"))
    with pytest.raises(thread_workspaces.SessionBusy, match="not taken back"):
        asyncio.run(take_back_during_a_send())

    assert len(fake_engine.messages) == 1
    assert workspace_follow_up_store.pending_follow_ups(pool)[THREAD].step == "waiting"


def test_a_stop_during_a_send_at_work_still_takes_the_waiting_message_back(client, pool, fake_engine, monkeypatch):
    async def stop_during_a_send() -> thread_sends.Interruption:
        async with workspace_follow_up_store.continuation_lock(pool, THREAD):
            return await thread_sends.interrupt(pool, THREAD)

    stopped: list[str] = []

    async def interrupt(thread_id: str) -> None:
        stopped.append(thread_id)

    monkeypatch.setattr(engine, "interrupt", interrupt)
    # The same lock without its wait of seconds
    monkeypatch.setattr(workspace_follow_up_store, "awaited_continuation_lock", workspace_follow_up_store.continuation_lock)
    fake_engine.status = "running"
    asyncio.run(thread_sends.send(pool, THREAD, "first", mode="followUp"))
    fake_engine.pending = [engine.PendingMessage(id="p1", delivery="queue", text="first", at="2026-11-19T10:06:00Z")]

    interruption = asyncio.run(stop_during_a_send())

    assert ([message.text for message in interruption.returned], stopped) == (["first"], [THREAD])


def test_a_message_only_reads_from_the_moment_the_merge_starts(client, pool, factory, fake_engine):
    fake_engine.outcome = FIXED
    asyncio.run(thread_workspaces.merge_now(pool, THREAD))
    asyncio.run(workspace_follow_up_store.move_follow_up(pool, THREAD, "waiting", "starting"))

    asyncio.run(thread_sends.send(pool, THREAD, "one more thing"))

    assert (fake_engine.reading, len(fake_engine.messages)) == ({THREAD}, 1)
    assert workspace_follow_up_store.pending_follow_ups(pool)[THREAD].step == "starting"


def test_the_fix_of_a_failed_merge_waits_for_a_reading_turn_and_is_asked_for_in_the_worktree(client, pool, factory, fake_engine):
    _click_merge(client)
    asyncio.run(thread_sends.send(pool, THREAD, "what merges?"))
    fake_engine.status = "running"
    factory.fail_landing()
    _advance(pool, rounds=2)
    told_while_reading = list(fake_engine.told)
    was_reading = THREAD in fake_engine.reading
    fake_engine.status = "idle"
    _advance(pool)

    assert (told_while_reading, was_reading) == ([], True)
    assert fake_engine.told == [(THREAD, "Merge failed, a fix is requested")]
    assert fake_engine.reading == set()
    assert "You are back in your worktree" in fake_engine.texts[0]
    assert GATE_FAILURE in fake_engine.texts[0]


def test_a_move_back_told_with_the_fix_of_a_failed_merge_is_not_told_again(client, pool, factory, fake_engine):
    _click_merge(client)
    asyncio.run(thread_sends.send(pool, THREAD, "what merges?"))
    factory.fail_landing()
    _advance(pool)
    asyncio.run(thread_sends.send(pool, THREAD, "and more"))

    assert "You are back in your worktree" in fake_engine.texts[0]
    [told_before_the_move] = fake_engine.added
    assert "You now read the main checkout" in told_before_the_move


def test_a_reading_fork_holds_up_no_landing(client, pool, factory, fake_engine):
    fork = _share_workspace(pool)
    fake_engine.reading = {fork}
    fake_engine.status_by_thread[fork] = "running"

    assert _click_merge(client)["state"] == "landing"


def test_a_request_without_a_free_slot_is_tried_again_and_then_told(client, pool, factory, fake_engine):
    _land_without_a_free_slot(factory)
    _workspace(client)
    asyncio.run(thread_workspaces.request_worktree(pool, THREAD, "Build the chart."))
    _advance(pool, rounds=workspace_follow_ups.MAX_WAKE_TRIES - 1)
    pending = workspace_follow_up_store.due_worktree_requests(pool)
    notices_while_trying = [notice for notice in _notices(pool) if "no free pi-slot" in notice]
    _advance(pool, rounds=3)

    assert (THREAD in pending, notices_while_trying) == (True, [])
    assert ["no free pi-slot" in notice for notice in _notices(pool)] == [False, True]
    assert (workspace_follow_up_store.due_worktree_requests(pool), fake_engine.told) == ({}, [])


def test_a_hold_during_a_fix_stops_the_next_try(client, pool, factory, fake_engine):
    _click_merge(client)
    factory.fail_landing()
    _advance(pool)
    asyncio.run(thread_sends.send(pool, THREAD, "stop, do not merge", mode="steer"))
    asyncio.run(thread_workspaces.hold_merge(pool, THREAD))
    fake_engine.outcome = fake_engine.user_outcome = FIXED
    _advance(pool, rounds=2)

    assert (factory.landing_count, workspace_follow_up_store.pending_follow_ups(pool)) == (1, {})


def test_a_merge_goes_on_as_scheduled_after_a_message_the_engine_refused(client, pool, factory, fake_engine, monkeypatch):
    async def refuse(*_args: object) -> str:
        assert workspace_follow_up_store.pending_follow_ups(pool)[THREAD].step == "answering"
        raise engine.EngineUnavailable("down")

    fake_engine.outcome = FIXED
    asyncio.run(thread_workspaces.merge_now(pool, THREAD))
    with monkeypatch.context() as patch:
        patch.setattr(engine, "send", refuse)
        with pytest.raises(engine.EngineUnavailable):
            asyncio.run(thread_sends.send(pool, THREAD, "wait"))
    landings_before = factory.landing_count
    _advance(pool)

    assert (landings_before, factory.landing_count) == (0, 1)


def test_a_conflict_is_merged_into_the_worktree_before_its_fix_is_asked_for(client, pool, factory, fake_engine):
    _click_merge(client)
    factory.fail_landing("conflict", "a.py conflicts")
    factory.view_of(f"ws-{THREAD}")["behind"] = 1
    _advance(pool)

    assert factory.calls.count("workspaces.sync") == 1
    [text] = fake_engine.texts
    assert "a.py conflicts" in text
    assert "`GIT_REPLACE_REF_BASE=refs/factory/landed/ git merge master`" in text


def test_the_agents_tools_reach_their_workspace_and_get_refusals_as_text(client, pool, factory, fake_engine, agent_tools):
    bodies = {"review": {"brief": BRIEF}, "worktree": {"task": "Build the chart."}}

    def ask(thread_id: str, action: str) -> tuple[int, Any]:
        path = f"/api/internal/tools/threads/{thread_id}/workspace/{action}"
        response = agent_tools.post(path, json=bodies.get(action))
        return response.status_code, response.json() if response.content else None

    assert ask(THREAD, "review") == (200, {"number": 1, "limit": 3})
    assert ask(OTHER_THREAD, "merge") == (204, None)
    assert ask(OTHER_THREAD, "hold") == (204, None)
    status, refusal = ask(OTHER_THREAD, "hold")
    assert (status, "No merge is pending" in refusal["detail"]) == (409, True)
    assert ask(OTHER_THREAD, "merge") == (204, None)
    status, refusal = ask(THREAD, "merge")
    assert (status, "reviewing" in refusal["detail"]) == (409, True)
    status, refusal = ask("unbound", "review")
    assert (status, "no workspace" in refusal["detail"]) == (409, True)
    status, refusal = ask(THREAD, "worktree")
    assert (status, "Make the change there now" in refusal["detail"]) == (409, True)
    status, refusal = ask("unbound", "worktree")
    assert (status, "no worktree of its own" in refusal["detail"]) == (409, True)
    fake_engine.reading = {THREAD}
    assert ask(THREAD, "worktree") == (204, None)
    factory.review_refusal = FactoryCallError("refused", "nothing to review")
    factory.view_of("ws-thread-2")
    asyncio.run(workspace_follow_up_store.end_follow_up(pool, OTHER_THREAD))
    assert ask(OTHER_THREAD, "review") == (409, {"detail": "nothing to review"})


def test_the_agents_answers_and_the_users_rulings_are_stored_as_reported(client, pool, factory, fake_engine, agent_tools):
    _finish_with_dispute(pool, factory)

    def ask(action: str, body: dict[str, Any]) -> int:
        path = f"/api/internal/tools/threads/{THREAD}/workspace/{action}"
        return agent_tools.post(path, json=body).status_code

    answer = {"finding": "f-one", "answer": "left_open", "reason": "Later"}
    ruling = {"finding": "f-one", "mustFix": False, "reason": "Rare"}
    report = {"summary": "Nothing changed.", "findings": [answer], "userRulings": [ruling]}
    assert ask("review", {"brief": BRIEF}) == 409
    assert ask("fixes", report | {"findings": [answer | {"reason": ""}]}) == 422
    assert ask("fixes", report | {"userRulings": [ruling | {"reason": ""}]}) == 422
    assert ask("fixes", report) == 204
    row = workspace_reviews._rows(pool, f"ws-{THREAD}")[-1]
    assert row["fix"] == {"summary": "Nothing changed.", "findings": [answer]}
    assert row["rulings"] == [{"finding": "f-one", "must_fix": False, "reason": "Rare"}]
    assert ask("review", {"brief": BRIEF}) == 200


def test_a_failed_merge_is_tried_again_with_its_gates(client, pool, factory):
    factory.view_of(f"ws-{THREAD}")["lastLand"] = {"ok": False, "reason": "gates", "detail": GATE_FAILURE}

    response = client.post(f"/api/threads/{THREAD}/workspace/retry")

    assert (response.status_code, response.json()["workspace"]["state"]) == (200, "landing")
    assert factory.landings == [{"id": f"ws-{THREAD}"}]


@pytest.mark.parametrize(
    ("merge", "failure"),
    [
        pytest.param({"step": "landing", "fix_attempt": 2}, "gates", id="fixes-used-up"),
        pytest.param({"step": "landing"}, "moved", id="no-fix-can-help"),
        pytest.param({"step": "waiting"}, None, id="turn-interrupted"),
    ],
)
def test_the_work_planned_for_after_a_failed_merge_follows_the_next_one(client, pool, factory, fake_engine, merge, failure):
    _store_raw(pool, "follow_up", STORED_MERGE | merge)
    if failure is not None:
        factory.view_of(f"ws-{THREAD}")["state"] = "landing"
        factory.fail_landing(failure)
    fake_engine.outcome = engine.TurnOutcome("interrupted")
    _advance(pool)
    [notice] = _notices(pool)

    factory.land_refusal = FactoryCallError("refused", "the target is locked")
    assert client.post(f"/api/threads/{THREAD}/workspace/retry").status_code == 409
    factory.land_refusal = None
    assert client.post(f"/api/threads/{THREAD}/workspace/retry").status_code == 200
    factory.view_of(f"ws-{THREAD}").update(state="landed", path=None)
    _workspace(client)

    assert "The agent was not woken to go on" in notice
    assert _stored_raw(pool, "follow_up") == STORED_WAKE
    assert _stored_raw(pool, "failed_merge_plan") is None


def _click_merge(client) -> dict[str, Any]:
    response = client.post(f"/api/threads/{THREAD}/workspace/land")
    assert response.status_code == 200, response.text
    return response.json()["workspace"]


@pytest.mark.parametrize("reason", ["gates", "conflict"])
def test_a_failed_landing_is_fixed_by_the_agent_and_lands_again(client, pool, factory, fake_engine, reason):
    clicked = _click_merge(client)
    _advance(pool)
    factory.fail_landing(reason)
    failed = _workspace(client)
    _advance(pool)
    while_fixing = _workspace(client)
    _advance(pool)
    landings_while_fixing = factory.landing_count
    fake_engine.outcome = FIXED
    _advance(pool)

    assert (clicked["state"], clicked["follow_up"]) == ("landing", None)
    assert failed["follow_up"] == while_fixing["follow_up"] == {"kind": "fix", "attempt": 1, "max_attempts": 2, "waits_for": []}
    assert fake_engine.told == [(THREAD, "Merge failed, a fix is requested")]
    assert GATE_FAILURE in fake_engine.texts[0]
    assert (landings_while_fixing, factory.landing_count) == (1, 2)
    assert _workspace(client)["state"] == "landing"


def _fail_every_landing_of_a_click(client, pool, factory: FakeFactory) -> None:
    _click_merge(client)
    for _ in range(3):
        factory.fail_landing()
        _advance(pool, rounds=3)


def test_the_third_failure_of_a_click_is_told_and_a_new_click_counts_from_zero(client, pool, factory, fake_engine):
    fake_engine.outcome = FIXED

    _fail_every_landing_of_a_click(client, pool, factory)

    assert (len(fake_engine.told), factory.landing_count) == (2, 3)
    [notice] = _notices(pool)
    assert GATE_FAILURE in notice
    assert _workspace(client)["follow_up"] is None

    _fail_every_landing_of_a_click(client, pool, factory)

    assert (len(fake_engine.told), factory.landing_count, len(_notices(pool))) == (4, 6, 2)


def _refuse_injection(fake_engine: FakeEngine) -> None:
    fake_engine.failure = engine.CapabilityUnsupported(409, "no injection", "injectContext")


def _end_turn(status: engine.TurnStatus) -> Callable[[FakeEngine], None]:
    def arrange(fake_engine: FakeEngine) -> None:
        fake_engine.outcome = engine.TurnOutcome(status)

    return arrange


@pytest.mark.parametrize(
    "arrange",
    [
        pytest.param(_refuse_injection, id="refused"),
        pytest.param(_end_turn("failed"), id="failed"),
        pytest.param(_end_turn("interrupted"), id="interrupted"),
    ],
)
def test_without_a_completed_fix_nothing_lands_and_the_failure_is_told(
    client, pool, factory, fake_engine, arrange
):
    arrange(fake_engine)

    _click_merge(client)
    factory.fail_landing()
    _advance(pool, rounds=3)

    assert factory.landing_count == 1
    [notice] = _notices(pool)
    assert GATE_FAILURE in notice
    assert workspace_follow_up_store.pending_follow_ups(pool) == {}


@pytest.mark.parametrize("reason", ["empty", "moved", "failed"])
def test_a_landing_no_fix_can_help_is_not_sent(client, pool, factory, fake_engine, reason):
    _click_merge(client)
    factory.fail_landing(reason)
    shown = _workspace(client)["follow_up"]
    _advance(pool, rounds=2)

    assert (shown, fake_engine.told, _notices(pool)) == (None, [], [])
    assert workspace_follow_up_store.pending_follow_ups(pool) == {}


def test_the_landing_waits_until_the_thread_is_idle(client, pool, factory, fake_engine):
    _click_merge(client)
    factory.fail_landing()
    _advance(pool)
    fake_engine.outcome = FIXED
    fake_engine.status = "running"
    _advance(pool)
    landings_while_running = factory.landing_count
    fake_engine.status = "idle"
    _advance(pool)

    assert (landings_while_running, factory.landing_count) == (1, 2)


def test_two_drivers_send_one_fix_and_land_once(client, pool, factory, fake_engine):
    fake_engine.outcome = FIXED
    _click_merge(client)
    factory.fail_landing()

    _advance_twice_at_once(pool)

    assert (len(fake_engine.told), factory.landing_count) == (1, 2)


def test_a_refused_merge_leaves_nothing_pending(client, pool, factory):
    factory.land_refusal = FactoryCallError("refused", "workspace is reviewing")

    response = client.post(f"/api/threads/{THREAD}/workspace/land")

    assert response.status_code == 409
    assert workspace_follow_up_store.pending_follow_ups(pool) == {}


@pytest.mark.parametrize("asked_by", ["review", "click"])
@pytest.mark.parametrize("is_side_question", [False, True], ids=["fork", "side-question"])
@pytest.mark.parametrize(("at_work", "ended"), [("running", "idle"), ("waiting", "failed")])
def test_a_merge_waits_until_every_session_of_the_worktree_is_idle(
    client, pool, factory, fake_engine, asked_by, is_side_question, at_work, ended
):
    sharing = _share_workspace(pool, is_side_question=is_side_question)
    fake_engine.status_by_thread[sharing] = at_work
    fake_engine.outcome = FIXED
    if asked_by == "click":
        _click_merge(client)
    else:
        _start_review(pool)
        factory.finish_review("approve", [])
    _advance(pool, rounds=3)
    landings_while_at_work = list(factory.landings)
    shown = [_workspace(client, thread_id)["follow_up"] for thread_id in (THREAD, sharing)]
    fake_engine.status_by_thread[sharing] = ended
    _advance(pool)

    waits_for = [_at_work(sharing, is_side_question=is_side_question)]
    assert landings_while_at_work == []
    assert shown == [_scheduled_merge(waits_for)] * 2
    assert (len(factory.landings), _notices(pool)) == (1, [])


def test_a_merge_waits_for_the_subagents_of_an_idle_session(client, pool, factory, fake_engine):
    fake_engine.outcome = FIXED
    fake_engine.with_subagents = {THREAD}
    _click_merge(client)
    _advance(pool, rounds=3)
    landings_while_at_work = list(factory.landings)
    shown = _workspace(client)["follow_up"]
    fake_engine.subagents_failure = engine.EngineUnavailable("restarting")
    _advance(pool)
    landings_while_unknown = list(factory.landings)
    fake_engine.subagents_failure = None
    fake_engine.with_subagents = set()
    _advance(pool)

    assert (landings_while_at_work, landings_while_unknown) == ([], [])
    assert shown == _scheduled_merge([_at_work(THREAD)])
    assert len(factory.landings) == 1


def test_the_next_try_after_a_fix_waits_for_a_running_fork(client, pool, factory, fake_engine):
    fork = _share_workspace(pool)
    _click_merge(client)
    factory.fail_landing()
    _advance(pool)
    fake_engine.outcome = FIXED
    fake_engine.status_by_thread[fork] = "running"
    _advance(pool, rounds=2)
    landings_while_running = len(factory.landings)
    shown = _workspace(client)["follow_up"]
    del fake_engine.status_by_thread[fork]
    _advance(pool)

    assert shown == {"kind": "fix", "attempt": 1, "max_attempts": 2, "waits_for": [_at_work(fork)]}
    assert (landings_while_running, len(factory.landings)) == (1, 2)


def test_an_idle_fork_and_a_running_session_of_another_workspace_hold_no_merge_up(client, pool, factory, fake_engine):
    _share_workspace(pool)
    fake_engine.status_by_thread[OTHER_THREAD] = "running"

    assert _click_merge(client)["state"] == "landing"


@pytest.mark.parametrize(
    ("failure", "landing_count"),
    [(engine.ThreadNotFound("unknown"), 1), (engine.EngineUnavailable("down"), 0)],
    ids=["unknown-session", "engine-down"],
)
def test_a_merge_waits_for_the_engines_answer_but_not_for_a_session_it_lost(
    client, pool, factory, fake_engine, failure, landing_count
):
    fork = _share_workspace(pool)
    fake_engine.unreadable[fork] = failure
    _click_merge(client)
    _advance(pool)
    landings_before = len(factory.landings)
    fake_engine.unreadable.clear()
    _advance(pool)

    assert (landings_before, len(factory.landings), _notices(pool)) == (landing_count, 1, [])


async def _send_message(pool: ConnectionPool, thread_id: str) -> None:
    await thread_sends.send(pool, thread_id, "one question")


async def _run_command(pool: ConnectionPool, thread_id: str) -> None:
    await thread_sends.run_command(pool, thread_id, "compact", "")


TURN_STARTS = pytest.mark.parametrize(
    ("start_turn", "engine_call"), [(_send_message, "send"), (_run_command, "command")], ids=["message", "command"]
)


@TURN_STARTS
def test_a_merge_waits_for_the_turn_a_fork_is_just_starting(
    client, pool, factory, fake_engine, monkeypatch, start_turn, engine_call
):
    fork = _share_workspace(pool)

    async def merge_while_the_turn_starts() -> None:
        turn_is_starting, turn_may_start = asyncio.Event(), asyncio.Event()

        async def start_slowly(*_args: object) -> str:
            turn_is_starting.set()
            await turn_may_start.wait()
            fake_engine.status_by_thread[fork] = "running"
            return USER_TURN

        monkeypatch.setattr(engine, engine_call, start_slowly)
        starting = asyncio.create_task(start_turn(pool, fork))
        await turn_is_starting.wait()
        await thread_workspaces.land(pool, THREAD)  # the engine still says that the fork is idle
        await workspace_follow_ups.advance(pool)
        assert factory.landings == []
        turn_may_start.set()
        await starting

    asyncio.run(merge_while_the_turn_starts())
    _advance(pool)
    landings_during_the_turn = list(factory.landings)
    fake_engine.status_by_thread[fork] = "idle"
    _advance(pool)

    assert (landings_during_the_turn, len(factory.landings)) == ([], 1)


@TURN_STARTS
def test_a_fork_only_reads_once_the_merge_came_first(
    client, pool, factory, fake_engine, monkeypatch, start_turn, engine_call
):
    fork = _share_workspace(pool)
    are_sessions_idle = thread_workspaces.are_sessions_idle
    awaited_folder_lock = workspace_follow_up_store.awaited_folder_lock

    async def merge_with_a_turn_waiting_for_the_folder() -> None:
        folder_is_wanted = asyncio.Event()
        starting: list[asyncio.Task[None]] = []

        def want_folder(*args: Any) -> Any:
            folder_is_wanted.set()
            return awaited_folder_lock(*args)

        async def ask_with_the_turn_about_to_start(*args: Any) -> bool:
            # Runs while the merge holds the folder and has not claimed its step.
            starting.append(asyncio.create_task(start_turn(pool, fork)))
            await folder_is_wanted.wait()
            return await are_sessions_idle(*args)

        monkeypatch.setattr(workspace_follow_up_store, "awaited_folder_lock", want_folder)
        monkeypatch.setattr(thread_workspaces, "are_sessions_idle", ask_with_the_turn_about_to_start)
        await thread_workspaces.land(pool, THREAD)
        await starting[0]

    asyncio.run(merge_with_a_turn_waiting_for_the_folder())

    assert (len(factory.landings), fake_engine.reading) == (1, {fork})
    assert len(fake_engine.messages) + len(fake_engine.commands) == 1


def test_a_message_to_the_idle_asking_thread_has_its_pending_merge_wait_for_the_answer(client, pool, factory, fake_engine):
    fork = _share_workspace(pool)
    fake_engine.status_by_thread[fork] = "running"
    _click_merge(client)
    [before] = workspace_follow_up_store.pending_follow_ups(pool).values()
    asyncio.run(thread_sends.send(pool, THREAD, "what merges?"))
    fake_engine.status_by_thread[fork] = "idle"

    assert asyncio.run(thread_workspaces.try_landing(pool, THREAD, before)) is None
    assert workspace_follow_up_store.pending_follow_ups(pool)[THREAD].turn == USER_TURN
    assert factory.landings == []


def test_a_message_queued_while_reading_is_taken_back_as_typed_and_the_merge_goes_on(client, pool, factory, fake_engine):
    _click_merge(client)
    asyncio.run(thread_sends.send(pool, THREAD, "how far is it?"))
    fake_engine.status = "running"
    asyncio.run(thread_sends.send(pool, THREAD, "and the docs?", mode="followUp"))
    [sent] = fake_engine.messages[1:]
    taken = asyncio.run(thread_sends.take_back(pool, THREAD, "p1"))

    assert fake_engine.reading == {THREAD}
    assert (sent, taken.text) == ("and the docs?", "and the docs?")
    assert workspace_follow_up_store.pending_follow_ups(pool)[THREAD].step == "landing"


@pytest.mark.parametrize("is_reading", [False, True], ids=["stopped-before-the-click", "stopped-while-reading"])
def test_a_stopped_turn_the_merge_does_not_depend_on_leaves_it_pending(client, pool, factory, fake_engine, is_reading):
    fork = _share_workspace(pool)
    fake_engine.status_by_thread = {fork: "running"} | ({THREAD: "running"} if is_reading else {})
    _click_merge(client)  # waits for no turn when the thread is idle, else for the running one
    fake_engine.status_by_thread, fake_engine.outcome = {}, FIXED
    fake_engine.reading = {THREAD} if is_reading else set()
    fake_engine.latest, fake_engine.queued_outcome = QUEUED_TURN, engine.TurnOutcome("interrupted")
    _advance(pool)

    assert (factory.landing_count, _notices(pool)) == (1, [])


def test_a_merge_the_busy_factory_refused_stays_pending_and_starts_in_the_next_round(client, pool, factory, fake_engine):
    factory.land_refusal = FactoryCallError("busy", "a session works in the workspace")
    clicked = _click_merge(client)
    _advance(pool)
    pending = workspace_follow_up_store.pending_follow_ups(pool)[THREAD]
    factory.land_refusal = None
    _advance(pool)

    assert clicked["follow_up"] == _scheduled_merge([])
    assert (pending.step, pending.fix_attempt, _notices(pool)) == ("waiting", None, [])
    assert factory.landings == [{"id": f"ws-{THREAD}", "skipGates": True}]


@pytest.mark.parametrize(
    ("step", "workspace_state", "pending_step", "notice_count"),
    [("asking", "open", None, 1), ("starting", "open", None, 1), ("starting", "landing", "landing", 0)],
    ids=["asking", "starting", "landing-started"],
)
def test_a_fix_step_its_worker_died_in_is_not_repeated(
    client, pool, factory, fake_engine, step, workspace_state, pending_step, notice_count
):
    _click_merge(client)
    factory.fail_landing()
    factory.view_of(f"ws-{THREAD}")["state"] = workspace_state
    assert asyncio.run(workspace_follow_up_store.move_follow_up(pool, THREAD, "landing", step))

    _advance(pool, rounds=2)

    pending = workspace_follow_up_store.pending_follow_ups(pool).get(THREAD)
    assert (fake_engine.told, factory.landing_count, len(_notices(pool))) == ([], 1, notice_count)
    assert (pending and pending.step) == pending_step


def test_an_ended_workspace_has_no_follow_up(client, pool, factory, fake_engine):
    _start_review(pool)
    factory.view_of(f"ws-{THREAD}")["state"] = "released"

    assert _workspace(client)["follow_up"] is None
    assert workspace_follow_up_store.pending_follow_ups(pool) == {}


CONFLICT = {"files": ["README.md"], "target": "master"}


@pytest.fixture
def moved_target(client, pool, tmp_path) -> Callable[..., str]:
    """Runs git in the repository of the threads' workspaces, whose `master` is a commit ahead of `ws/work`."""

    def git(*args: str) -> str:
        return run_git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.test", *args).stdout

    git("init", "-q", "-b", "master")
    git("commit", "-q", "--allow-empty", "-m", "base")
    git("branch", "ws/work")
    git("commit", "-q", "--allow-empty", "-m", "landed by another session")
    with pool.connection() as connection:
        connection.execute("UPDATE thread_workspaces SET repo = %s", (str(tmp_path),))
        connection.execute("UPDATE thread_workspaces SET ended_state = 'released' WHERE thread_id = %s", (OTHER_THREAD,))
    return git


def _follow(pool, reported: workspace_follow_ups.ReportedTips | None = None) -> None:
    asyncio.run(workspace_follow_ups.follow_targets(pool, {} if reported is None else reported))


def test_a_target_branch_is_reported_once_per_move(moved_target, pool, factory, fake_engine):
    reported: workspace_follow_ups.ReportedTips = {}
    _follow(pool, reported)
    _follow(pool, reported)
    assert factory.reported == ["master"]

    moved_target("commit", "-q", "--allow-empty", "-m", "another")
    _follow(pool, reported)
    assert factory.reported == ["master", "master"]
    assert fake_engine.told == []


def test_the_reported_branch_is_the_workspaces_own_target(moved_target, pool, factory):
    moved_target("branch", "release")
    with pool.connection() as connection:
        connection.execute("UPDATE thread_workspaces SET target = 'release' WHERE thread_id = %s", (THREAD,))
    _follow(pool)
    assert factory.reported == ["release"]


def test_a_move_that_was_not_reported_is_reported_later(moved_target, pool, factory):
    reported: workspace_follow_ups.ReportedTips = {}
    factory.report_failure = FactoryCallError("invalid", "unknown action")
    _follow(pool, reported)
    factory.report_failure = None
    _follow(pool, reported)
    assert factory.reported == ["master"]


def test_a_conflict_goes_to_the_idle_agent_once_and_again_when_it_comes_back(moved_target, pool, factory, fake_engine):
    factory.conflict = CONFLICT
    _follow(pool)
    _follow(pool)
    assert fake_engine.told == [(THREAD, "Conflict with master, a fix is requested")]
    assert "`README.md`" in fake_engine.texts[0]

    factory.conflict = None
    _follow(pool)
    factory.conflict = CONFLICT
    _follow(pool)
    assert len(fake_engine.told) == 2


def test_a_round_without_a_change_starts_no_factory_call(moved_target, pool, factory, fake_engine, tmp_path, scratch_pi_agent_dir):
    record_file = scratch_pi_agent_dir / "factory" / "workspaces" / f"ws-{THREAD}.json"
    record_file.parent.mkdir(parents=True)
    reported: workspace_follow_ups.ReportedTips = {}

    def record_conflict(conflict: dict[str, Any] | None) -> None:
        factory.conflict = conflict
        record = {"repo": str(tmp_path), "branch": "ws/work", "target": "master", "conflict": conflict}
        written = record_file.with_suffix(".tmp")
        written.write_text(json.dumps(record))
        written.replace(record_file)

    def calls_of_a_round() -> list[str]:
        calls_before = len(factory.calls)
        _follow(pool, reported)
        return factory.calls[calls_before:]

    conflict = CONFLICT | {"since": "commit-1"}
    record_conflict(conflict)
    first_round, unchanged_round = calls_of_a_round(), calls_of_a_round()
    told_of_the_first = len(fake_engine.told)
    record_conflict(None)
    resolved_rounds = [calls_of_a_round(), calls_of_a_round()]
    record_conflict(conflict)
    calls_of_a_round()

    assert (first_round, unchanged_round) == (["workspaces.targetMoved", "workspaces.get"], [])
    assert resolved_rounds == [["workspaces.get"], []]
    assert (told_of_the_first, len(fake_engine.told)) == (1, 2)


def test_a_workspace_that_cannot_be_read_leaves_the_others_conflicts_alone(moved_target, pool, factory, fake_engine):
    with pool.connection() as connection:
        connection.execute("UPDATE thread_workspaces SET ended_state = NULL")
    factory.conflict = CONFLICT
    factory.view_of(f"ws-{OTHER_THREAD}").update(state="conflict", conflict=CONFLICT)
    for unreadable, readable in ((THREAD, OTHER_THREAD), (OTHER_THREAD, THREAD)):
        factory.unreadable_id = f"ws-{unreadable}"
        fake_engine.told.clear()
        _follow(pool)
        assert [thread_id for thread_id, _ in fake_engine.told] == [readable]


def test_a_workspace_the_factory_no_longer_knows_is_skipped_without_a_warning(moved_target, pool, factory, fake_engine, caplog):
    factory.conflict = CONFLICT
    factory.forgotten_id = f"ws-{THREAD}"
    _follow(pool)

    assert "workspaces.get" in factory.calls
    assert fake_engine.told == []
    assert caplog.records == []


def test_a_partly_resolved_conflict_wakes_the_idle_agent_only_for_a_new_file(moved_target, pool, factory, fake_engine):
    for files in (["a", "b"], ["b"], ["a", "b"]):
        factory.conflict = {"files": files, "target": "master"}
        _follow(pool)
    assert len(fake_engine.told) == 1

    factory.conflict = {"files": ["b", "c"], "target": "master"}
    _follow(pool)
    assert len(fake_engine.told) == 2


def test_a_later_conflict_in_a_told_file_wakes_the_agent_though_no_round_saw_the_first_one_resolved(
    moved_target, pool, factory, fake_engine
):
    for since in ("commit-1", "commit-1", "commit-2"):
        factory.conflict = {"files": ["a"], "target": "master", "since": since}
        _follow(pool)
    assert len(fake_engine.told) == 2


def test_a_round_without_a_conflict_asks_the_engine_nothing(moved_target, pool, factory, fake_engine, monkeypatch):
    async def get_thread(thread_id: str) -> engine.ThreadSummary:
        raise AssertionError(f"asked for the status of {thread_id}")

    monkeypatch.setattr(engine, "get_thread", get_thread)
    factory.conflict = None
    _follow(pool)
    assert fake_engine.told == []


def test_a_conflict_the_running_agent_was_told_does_not_wake_it_again(moved_target, pool, factory, fake_engine):
    factory.conflict = {"files": ["b"], "target": "master", "toldFiles": ["a", "b"]}
    _follow(pool)
    assert fake_engine.told == []


@pytest.mark.parametrize(
    ("failure", "later_tellings"),
    [
        pytest.param(engine.EngineUnreached("down"), 1, id="did-not-reach-the-agent"),
        # A timeout does not prove the engine dropped the text
        pytest.param(engine.EngineUnavailable("timed out"), 0, id="agent-may-have-got-it"),
    ],
)
def test_a_conflict_is_told_later_only_when_it_surely_did_not_reach_the_agent(
    moved_target, pool, factory, fake_engine, failure, later_tellings
):
    factory.conflict = CONFLICT
    fake_engine.failure = failure
    _follow(pool)
    fake_engine.failure = None
    _follow(pool)
    assert len(fake_engine.told) == later_tellings


def test_no_conflict_is_told_under_a_running_turn_a_follow_up_or_a_message_being_sent(moved_target, pool, factory, fake_engine):
    factory.conflict = CONFLICT
    fake_engine.status = "running"
    _follow(pool)
    fake_engine.status = "idle"

    async def follow_while_a_message_is_sent() -> None:
        async with workspace_follow_up_store.awaited_folder_lock(pool, f"ws-{THREAD}"):
            await workspace_follow_ups.follow_targets(pool, {})

    asyncio.run(follow_while_a_message_is_sent())
    told_before_the_review = list(fake_engine.told)
    _start_review(pool)
    _follow(pool)
    assert told_before_the_review == []
    assert "Conflict with master, a fix is requested" not in [summary for _, summary in fake_engine.told]


def test_a_running_fork_in_the_same_folder_holds_the_conflict_back(moved_target, pool, factory, fake_engine, monkeypatch):
    factory.conflict = CONFLICT
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_workspaces SET workspace_id = %s, is_opener = false, ended_state = NULL WHERE thread_id = %s",
            (f"ws-{THREAD}", OTHER_THREAD),
        )
    summary_of = fake_engine.get_thread

    async def get_thread(thread_id: str) -> engine.ThreadSummary:
        fake_engine.status = "running" if thread_id == OTHER_THREAD else "idle"
        return await summary_of(thread_id)

    monkeypatch.setattr(engine, "get_thread", get_thread)
    _follow(pool)
    assert fake_engine.told == []
