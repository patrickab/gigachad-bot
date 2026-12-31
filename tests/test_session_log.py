import pytest

from backend.identity import get_request_identity
from backend.routes import threads, tool_server
from lib.threads.session_log import SessionLogs
from tests.support.database import clean_database_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.genai_host import AUTHORIZED, genai_host_token_fixture  # noqa: F401
from tests.support.routes import request_identity, route_client, route_pool_fixture  # noqa: F401
from tests.support.threads import (  # noqa: F401
    idle_all_threads_events_fixture,
    repository_store_fixture,
    thread_owner,
)

pytestmark = pytest.mark.usefixtures("clean_database", "genai_host_token")

DECISION = {
    "code": "D1",
    "question": "Ship it?",
    "background": "Tests pass.",
    "options": ["Yes", "No"],
    "recommendation": "Yes, it is ready",
}


def _report(thread_id: str, headers: dict[str, str] = AUTHORIZED, **report: object) -> int:
    client = route_client(tool_server.router)
    return client.post(f"/api/internal/tools/threads/{thread_id}/log", json=report, headers=headers).status_code


def _get(user_id, path: str):
    client = route_client(threads.router, overrides={get_request_identity: request_identity(user_id=user_id)})
    return client.get(f"/api/threads/{path}")


def _briefing(user_id) -> dict:
    return _get(user_id, "briefings").json()["briefings"]["mine"]


def _answers(user_id) -> dict[str, str | None]:
    """The answer of each decision by code, None while it is open."""
    decisions = _get(user_id, "mine/log").json()["decisions"]
    return {decision["code"]: decision["answer"] if decision["answeredAt"] else None for decision in decisions}


def test_the_log_holds_every_report_and_the_briefing_the_newest(pool):
    alice = thread_owner(pool, "mine", "silent")
    assert _report("mine", status="Started") == 204
    assert _report("mine", status="Shipped", done="- 204 s -> 127 s") == 204

    entries = _get(alice, "mine/log").json()["entries"]

    assert [(entry["status"], entry["done"]) for entry in entries] == [("Shipped", "- 204 s -> 127 s"), ("Started", "")]
    briefings = _get(alice, "briefings").json()["briefings"]
    assert briefings == {"mine": {"at": entries[0]["at"], "status": "Shipped", "answeredAt": None, "openDecisions": 0}}


def test_a_decision_stays_open_through_messages_and_reports_that_do_not_name_it(pool):
    alice = thread_owner(pool, "mine")
    _report("mine", status="Blocked", decisions=[DECISION])
    SessionLogs(pool).note_message("mine", "D1: why?")
    assert _briefing(alice)["answeredAt"] is not None

    _report("mine", status="Something else got done")

    assert _answers(alice) == {"D1": None}
    assert _briefing(alice)["openDecisions"] == 1


def test_closing_the_news_marks_what_was_read_and_leaves_later_reports_and_decisions(pool):
    alice = thread_owner(pool, "mine")
    _report("mine", status="Read", decisions=[DECISION])
    read = SessionLogs(pool).entries("mine")[0]
    _report("mine", status="Arrived meanwhile")

    SessionLogs(pool).mark_seen("mine", read.at)

    seen = {entry.status: entry.answered_at is not None for entry in SessionLogs(pool).entries("mine")}
    assert seen == {"Read": True, "Arrived meanwhile": False}
    assert _briefing(alice)["openDecisions"] == 1


def test_a_message_answers_the_decisions_it_names_and_leaves_the_others_open(pool):
    alice = thread_owner(pool, "mine")
    _report("mine", status="Blocked", decisions=[DECISION, {**DECISION, "code": "D2"}, {**DECISION, "code": "D11"}])

    SessionLogs(pool).note_message("mine", "And hurry\n\nD1 Ship it? → O1 Yes\n\nD11 Ship it? → O2 No")

    assert _answers(alice) == {"D1": "O1 Yes", "D2": None, "D11": "O2 No"}
    assert _briefing(alice)["openDecisions"] == 1


def test_the_agent_settles_what_was_decided_in_the_chat_but_never_overwrites_an_answer(pool):
    alice = thread_owner(pool, "mine")
    _report("mine", status="Blocked", decisions=[DECISION, {**DECISION, "code": "D2"}])
    SessionLogs(pool).note_message("mine", "D1 Ship it? → No")

    _report("mine", status="Going on", settled=[{"code": "D1", "answer": "Yes"}, {"code": "D2", "answer": "Moot"}])

    assert _answers(alice) == {"D1": "No", "D2": "Moot"}


@pytest.mark.parametrize(
    ("asked_again", "answer"),
    [({"background": "Now with numbers."}, "Yes"), ({"question": "Ship it without tests?"}, None)],
)
def test_an_answer_holds_until_its_code_asks_another_question(pool, asked_again, answer):
    alice = thread_owner(pool, "mine")
    _report("mine", status="Blocked", decisions=[DECISION])
    SessionLogs(pool).note_message("mine", "D1 Ship it? → Yes")

    _report("mine", status="Blocked again", decisions=[{**DECISION, **asked_again}])

    assert _answers(alice) == {"D1": answer}


def test_the_last_of_two_answers_in_one_message_counts(pool):
    alice = thread_owner(pool, "mine")
    _report("mine", status="Blocked", decisions=[DECISION])

    SessionLogs(pool).note_message("mine", "D1 Ship it? → O1 Yes\n\nD1 Ship it? → O2 No")

    assert _answers(alice) == {"D1": "O2 No"}


def test_a_later_answer_replaces_the_earlier_one(pool):
    alice = thread_owner(pool, "mine")
    _report("mine", status="Blocked", decisions=[DECISION])
    SessionLogs(pool).note_message("mine", "D1 Ship it? → O1 Yes")

    SessionLogs(pool).note_message("mine", "D1 Ship it? → O2 No")

    assert _answers(alice) == {"D1": "O2 No"}


@pytest.mark.parametrize(("answered_since", "answer"), [(None, None), ("D1 Ship it? → O2 No", "O2 No")])
def test_a_message_taken_back_opens_what_it_answered_unless_answered_anew(pool, answered_since, answer):
    alice = thread_owner(pool, "mine")
    _report("mine", status="Blocked", decisions=[DECISION])
    logs = SessionLogs(pool)
    logs.note_message("mine", "D1 Ship it? → O1 Yes")
    if answered_since:
        logs.note_message("mine", answered_since)

    logs.withdraw_message("mine", "D1 Ship it? → O1 Yes")

    assert _answers(alice) == {"D1": answer}


def test_a_report_that_settles_an_unknown_decision_is_refused_whole(pool):
    alice = thread_owner(pool, "mine")
    _report("mine", status="Blocked", decisions=[DECISION])

    assert _report("mine", status="Going on", settled=[{"code": "D-1", "answer": "Yes"}]) == 409

    assert _answers(alice) == {"D1": None}
    assert _briefing(alice)["status"] == "Blocked"


def test_another_users_log_stays_hidden(pool):
    thread_owner(pool, "mine")
    bob = thread_owner(pool, "his")
    _report("mine", status="Private")

    assert _get(bob, "mine/log").status_code == 404
    assert _get(bob, "briefings").json() == {"briefings": {}}


def test_a_report_is_refused_without_genai_hosts_token_or_for_an_unknown_thread(pool):
    thread_owner(pool, "mine")

    assert _report("mine", headers={"Authorization": "Bearer wrong"}, status="x") == 401
    assert _report("unknown", status="x") == 404


def test_a_topic_keeps_the_newest_history_and_its_reports_keep_their_texts(pool):
    alice = thread_owner(pool, "mine")
    _report("mine", status="Before the topics")
    _report("mine", topic="Speed", status="Slow", history=["Runs take 204 s"], decisions=[DECISION])
    _report("mine", topic="Looks", status="Restyled", history=["New look"])
    _report("mine", topic="Speed", status="Fast", history=["Runs take 127 s, not 204 s"])
    _report("mine", topic="Looks", status="A report without a list")

    log = _get(alice, "mine/log").json()

    topics = {topic["title"]: topic["history"] for topic in log["topics"]}
    assert topics == {"Speed": ["Runs take 127 s, not 204 s"], "Looks": ["New look"]}
    assert [(entry["topic"], entry["status"]) for entry in log["entries"]][1:] == [
        ("Speed", "Fast"),
        ("Looks", "Restyled"),
        ("Speed", "Slow"),
        ("", "Before the topics"),
    ]
    assert log["decisions"][0]["topic"] == "Speed"
    read_by_agent = route_client(tool_server.router).get("/api/internal/tools/threads/mine/log/topics", headers=AUTHORIZED)
    assert read_by_agent.json() == log["topics"]
