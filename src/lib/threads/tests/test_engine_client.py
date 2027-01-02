import asyncio
import base64
from collections.abc import Callable
import contextlib
from http import HTTPStatus
import json
from time import perf_counter

import httpx
import pytest
from websockets.asyncio.server import ServerConnection, serve

from lib.model_access import genai_host
from lib.threads import engine
from lib.threads.thread_configs import Deviations, ThreadAgent
from tests.support.genai_host import genai_host_token_fixture  # noqa: F401
from tests.support.threads import (
    SESSION,
    THREAD_ID,
    TOKEN,
    FakeEngine,
    idle_all_threads_events_fixture,  # noqa: F401
    repository_store_fixture,  # noqa: F401
)

pytestmark = pytest.mark.usefixtures("genai_host_token")

UNSUPPORTED = (409, {"error": {"code": "unsupported", "message": "no dialogs", "capability": "dialogs"}})

Answer = Callable[[list], object]


def _fake(monkeypatch, answers: dict[str, object]) -> FakeEngine:
    fake = FakeEngine(answers)
    monkeypatch.setattr(genai_host, "_transport", httpx.MockTransport(fake.handle))
    return fake


@pytest.mark.parametrize(
    ("dialogs", "status"),
    [([], "running"), ([{"requestId": "d1"}], "waiting"), (UNSUPPORTED, "running")],
)
async def test_a_session_summary_maps_to_a_thread_summary(monkeypatch, dialogs, status):
    _fake(monkeypatch, {"getSession": SESSION, "pendingDialogs": dialogs})

    summary = await engine.get_thread(THREAD_ID)

    assert summary.model_dump(by_alias=True) == {
        "threadId": THREAD_ID,
        "title": "Fix the tests",
        "cwd": "/home/me/git/app",
        "harness": "pi",
        "model": {"harness": "pi", "model": "claude-sonnet", "thinking": "high"},
        "role": None,
        "agent": None,
        "createdAt": "2026-11-19T10:00:00.000Z",
        "updatedAt": "2026-11-19T10:05:00.000Z",
        "readAt": None,
        "status": status,
        "archived": False,
        "pinned": True,
        "isReadOnly": False,
        "parentThreadId": "thread-0",
        "harnessSessionId": "pi-session-1",
        "imported": None,
        "isSupervisor": False,
    }


@pytest.mark.parametrize(("sent", "read"), [({}, "listed"), ({"visibility": "hidden"}, "hidden")])
async def test_a_session_without_a_visibility_reads_as_listed(monkeypatch, sent, read):
    _fake(monkeypatch, {"getSession": SESSION | sent, "pendingDialogs": []})

    assert (await engine.get_thread(THREAD_ID)).visibility == read


async def test_create_thread_without_deviations_sends_only_the_role(monkeypatch, tmp_path):
    fake = _fake(monkeypatch, {"createSession": SESSION, "pendingDialogs": []})

    await engine.create_thread(tmp_path, Deviations(), role="workbench-latex")

    assert fake.args_of("createSession") == [[{"role": "workbench-latex", "workspace": str(tmp_path), "deviations": {}}]]


async def test_create_thread_without_a_role_starts_on_the_coding_role_with_its_deviations(monkeypatch, tmp_path):
    fake = _fake(monkeypatch, {"createSession": SESSION, "pendingDialogs": []})
    model = engine.ModelRef(harness="pi-bare", model="mistral/mistral-5-0-nano")

    await engine.create_thread(tmp_path, Deviations.of_model(model))

    deviations = {"harness": "pi-bare", "model": "mistral/mistral-5-0-nano"}
    assert fake.args_of("createSession") == [[{"role": "coding", "workspace": str(tmp_path), "deviations": deviations}]]


async def test_create_thread_names_its_agent_without_the_stored_name(monkeypatch, tmp_path):
    fake = _fake(monkeypatch, {"createSession": SESSION, "pendingDialogs": []})

    await engine.create_thread(tmp_path, Deviations(), agent=ThreadAgent(id="own:reviewer", version=None, name="Reviewer"))

    agent = {"id": "own:reviewer", "version": None}
    expected = {"role": "coding", "workspace": str(tmp_path), "deviations": {}, "agent": agent}
    assert fake.args_of("createSession") == [[expected]]


async def test_list_threads_leaves_unknown_threads_out(monkeypatch):
    def session(args: list) -> object:
        return SESSION if args[0] == THREAD_ID else (404, {"error": {"code": "not_found", "message": "unknown"}})

    _fake(monkeypatch, {"getSession": session, "pendingDialogs": []})

    summaries = await engine.list_threads(["gone", THREAD_ID])

    assert [summary.thread_id for summary in summaries] == [THREAD_ID]


async def test_search_threads_names_the_wanted_threads_to_the_engine(monkeypatch):
    match = {"session": THREAD_ID, "snippet": "the needle", "item": "item-1"}
    fake = _fake(monkeypatch, {"search": [match]})

    results = await engine.search_threads(["thread-2", THREAD_ID], "needle")

    assert fake.args_of("search") == [["needle", {"sessions": [THREAD_ID, "thread-2"]}]]
    assert results == [
        engine.ThreadSearchResult(
            thread_id=THREAD_ID, hits=[engine.SearchHit(item_id="item-1", ordinal=0, snippet="the needle")]
        )
    ]


def _directory_stream(monkeypatch) -> asyncio.Queue:
    """Fake the all-threads stream: events put on the returned queue arrive on it, `None` ends it."""
    events: asyncio.Queue = asyncio.Queue()

    async def stream():
        while (event := await events.get()) is not None:
            yield event

    async def open_all_events(cursor=None):
        return stream()

    monkeypatch.setattr(engine, "open_all_events", open_all_events)
    return events


async def _settled() -> None:
    for _ in range(10):
        await asyncio.sleep(0)


async def test_the_directory_fetches_each_asked_thread_once(monkeypatch):
    second = {**SESSION, "id": "thread-2", "status": "idle", "title": "Second"}

    def session(args: list) -> object:
        if args[0] == "gone":
            return (404, {"error": {"code": "not_found", "message": "unknown"}})
        return SESSION if args[0] == THREAD_ID else second

    fake = _fake(monkeypatch, {"getSession": session, "pendingDialogs": [{"requestId": "d1"}]})
    _directory_stream(monkeypatch)
    engine.start_directory()
    try:
        first, again = await asyncio.gather(
            engine.list_threads(["thread-2", "gone", THREAD_ID]), engine.list_threads([THREAD_ID, "gone"])
        )
        later = await engine.list_threads(["thread-2", "gone", THREAD_ID])
    finally:
        await engine.stop_directory()

    assert [(summary.thread_id, summary.status) for summary in first] == [("thread-2", "idle"), (THREAD_ID, "waiting")]
    assert [summary.thread_id for summary in again] == [THREAD_ID]
    assert later == first
    assert sorted(args[0] for args in fake.args_of("getSession")) == ["gone", THREAD_ID, "thread-2"]
    assert fake.args_of("list") == []
    assert fake.args_of("pendingDialogs") == [[THREAD_ID]]


async def test_the_directory_follows_the_event_stream(monkeypatch):
    _fake(monkeypatch, {"getSession": {**SESSION, "status": "idle"}})
    events = _directory_stream(monkeypatch)
    engine.start_directory()
    try:
        await engine.list_threads([THREAD_ID])
        renamed = {**SESSION, "title": "Renamed"}
        await events.put({"type": "session.updated", "session": THREAD_ID, "summary": renamed, "cursor": "1"})
        await events.put({"type": "dialog.requested", "session": THREAD_ID, "cursor": "2"})
        await _settled()
        [waiting] = await engine.list_threads([THREAD_ID])
        await events.put({"type": "session.deleted", "session": THREAD_ID, "cursor": "3"})
        await _settled()
        gone = await engine.list_threads([THREAD_ID])
    finally:
        await engine.stop_directory()

    assert (waiting.title, waiting.status) == ("Renamed", "waiting")
    assert gone == []


@pytest.mark.parametrize(
    "overtaking",
    [{"type": "session.updated", "summary": SESSION | {"status": "idle"}}, {"type": "turn.ended"}],
    ids=["event with the summary", "event without it"],
)
@pytest.mark.parametrize("is_listed_read", [False, True], ids=["direct read", "read for a list"])
async def test_a_read_that_an_event_overtook_does_not_bring_back_the_older_status(monkeypatch, overtaking, is_listed_read):
    answer_dialogs = asyncio.Event()
    status = "running"

    async def handle(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["method"] == "getSession":
            return httpx.Response(200, json={"result": SESSION | {"status": status}})
        await answer_dialogs.wait()
        return httpx.Response(200, json={"result": []})

    monkeypatch.setattr(genai_host, "_transport", httpx.MockTransport(handle))
    events = _directory_stream(monkeypatch)
    engine.start_directory()
    try:
        await engine.list_threads([])  # until the stream is connected
        read = engine.list_threads([THREAD_ID]) if is_listed_read else engine.get_thread(THREAD_ID)
        reading = asyncio.create_task(read)
        await _settled()
        status = "idle"
        await events.put(overtaking | {"session": THREAD_ID, "cursor": "1"})
        await _settled()
        answer_dialogs.set()
        await reading
        [listed] = await engine.list_threads([THREAD_ID])
    finally:
        await engine.stop_directory()

    assert listed.status == "idle"


async def test_a_reconnected_stream_forgets_what_it_may_have_missed(monkeypatch):
    fake = _fake(monkeypatch, {"getSession": SESSION, "pendingDialogs": []})
    events = _directory_stream(monkeypatch)
    monkeypatch.setattr(engine, "DIRECTORY_RETRY_SECONDS", 0)
    engine.start_directory()
    try:
        await engine.list_threads([THREAD_ID])
        await events.put(None)
        await _settled()
        await engine.list_threads([THREAD_ID])
    finally:
        await engine.stop_directory()

    assert fake.args_of("getSession") == [[THREAD_ID], [THREAD_ID]]


async def test_a_list_during_a_long_outage_answers_the_last_known_state(monkeypatch):
    _fake(monkeypatch, {"getSession": SESSION, "pendingDialogs": []})
    events = _directory_stream(monkeypatch)
    monkeypatch.setattr(engine, "DIRECTORY_RETRY_SECONDS", 0)

    async def refused(cursor=None):
        raise engine.EngineUnavailable("refused")

    engine.start_directory()
    try:
        before = await engine.list_threads([THREAD_ID])
        monkeypatch.setattr(engine, "open_all_events", refused)
        monkeypatch.setattr(engine, "TIMEOUT_SECONDS", 0.05)
        await events.put(None)
        await _settled()
        during = await engine.list_threads([THREAD_ID])
    finally:
        await engine.stop_directory()

    assert during == before
    assert [summary.thread_id for summary in during] == [THREAD_ID]


async def test_list_threads_asks_for_a_bounded_number_of_summaries_at_once(monkeypatch):
    in_flight = 0
    most_in_flight = 0

    async def summary_or_none(thread_id: str) -> None:
        nonlocal in_flight, most_in_flight
        in_flight += 1
        most_in_flight = max(most_in_flight, in_flight)
        await asyncio.sleep(0)
        in_flight -= 1

    monkeypatch.setattr(engine, "_thread_or_none", summary_or_none)

    await engine.list_threads([f"thread-{index}" for index in range(engine.LIST_CONCURRENCY * 4)])

    assert most_in_flight == engine.LIST_CONCURRENCY


async def test_harness_capabilities_dump_as_a_string_list(monkeypatch):
    model = {"id": "claude-sonnet", "label": "Sonnet", "contextWindow": 200000, "thinkingLevels": ["off", "high"]}
    _fake(monkeypatch, {"harnesses": [{"id": "pi", "label": "Pi", "capabilities": ["steer", "queue"], "models": [model]}]})

    [harness] = await engine.harnesses()

    dumped = harness.model_dump(by_alias=True)
    assert dumped["capabilities"] == ["steer", "queue"]
    assert dumped["models"] == [model]
    assert (dumped["available"], dumped["unavailableReason"]) == (True, None)


@pytest.mark.parametrize(("mode", "delivery"), [("prompt", "send"), ("steer", "steer"), ("followUp", "queue")])
async def test_send_modes_map_to_deliveries_and_answer_the_started_turn(monkeypatch, mode, delivery):
    fake = _fake(monkeypatch, {"send": "turn-1"})

    turn = await engine.send(THREAD_ID, "hello", [engine.ImageRef(mime_type="image/png", data=b"\x89PNG")], mode=mode)

    assert turn == "turn-1"
    [[thread_id, turn_input]] = fake.args_of("send")
    assert thread_id == THREAD_ID
    assert turn_input == {
        "message": [
            {"type": "text", "text": "hello"},
            {"type": "image", "mimeType": "image/png", "data": base64.b64encode(b"\x89PNG").decode()},
        ],
        "delivery": delivery,
    }


@pytest.mark.parametrize("is_repeat", [False, True])
async def test_a_keyed_send_passes_its_key_and_tells_a_repeat(monkeypatch, is_repeat):
    fake = _fake(monkeypatch, {"sendOnce": {"turn": "turn-1", "isRepeat": is_repeat}})

    sent = await engine.send_once(THREAD_ID, "hello", [engine.ImageRef(mime_type="image/png", data=b"\x89PNG")], "key-1")

    assert sent == engine.SentOnce(turn="turn-1", is_repeat=is_repeat)
    image = {"type": "image", "mimeType": "image/png", "data": base64.b64encode(b"\x89PNG").decode()}
    keyed_input = {"message": [{"type": "text", "text": "hello"}, image], "key": "key-1"}
    assert fake.args_of("sendOnce") == [[THREAD_ID, keyed_input]]


@pytest.mark.parametrize("turn", ["turn-1", None])
async def test_the_turn_of_a_key_is_none_while_the_thread_holds_no_message_with_it(monkeypatch, turn):
    fake = _fake(monkeypatch, {"sentTurn": turn})

    assert await engine.sent_turn(THREAD_ID, "key-1") == turn
    assert fake.args_of("sentTurn") == [[THREAD_ID, "key-1"]]


async def test_an_engine_without_keyed_sends_is_outdated_and_gets_no_send_without_the_key(monkeypatch):
    outdated = (503, {"error": {"code": "outdated", "message": "no such operation"}})
    fake = _fake(monkeypatch, {"sendOnce": outdated, "sentTurn": outdated})

    with pytest.raises(engine.EngineOutdated):
        await engine.send_once(THREAD_ID, "hello", [], "key-1")
    with pytest.raises(engine.EngineOutdated):
        await engine.sent_turn(THREAD_ID, "key-1")
    assert [method for method, _ in fake.calls] == ["sendOnce", "sentTurn"]


@pytest.mark.parametrize("trailing_turn", ["crashed-turn", ""], ids=["of-an-older-turn", "raised-while-idle"])
@pytest.mark.parametrize("trailing_type", ["notice", "status"])
async def test_the_latest_turn_is_the_conversations_not_a_trailing_notices(monkeypatch, trailing_type, trailing_turn):
    stored = [
        {"id": "1", "type": "user", "turn": "crashed-turn"},
        {"id": "2", "type": "user", "turn": "last-turn"},
        {"id": "3", "type": trailing_type, "turn": trailing_turn},
    ]
    _fake(monkeypatch, {"transcript": {"items": stored, "nextCursor": None}})

    assert await engine.latest_turn("thread-1") == "last-turn"


@pytest.mark.parametrize(
    ("key", "answer", "sent_key", "turn"),
    [
        ("result-1", {"into": "started", "turn": "own-turn"}, {"key": "result-1"}, "own-turn"),
        ("result-1", {"into": "held"}, {"key": "result-1"}, "last-turn"),
        (None, {"into": "running", "turn": "own-turn"}, {}, "own-turn"),
    ],
    ids=["keyed", "repeated", "without-key"],
)
async def test_an_injection_passes_its_key_and_always_names_a_turn(monkeypatch, key, answer, sent_key, turn):
    stored = [{"id": "1", "type": "user", "turn": "last-turn"}]
    fake = _fake(monkeypatch, {"injectContext": answer, "transcript": {"items": stored, "nextCursor": None}})

    assert await engine.inject("thread-1", "the result", "Review ended", key=key) == turn
    [[_, context]] = fake.args_of("injectContext")
    assert {name: value for name, value in context.items() if name == "key"} == sent_key


async def test_items_reads_the_whole_transcript_in_one_call(monkeypatch):
    stored = [{"id": "1", "type": "user"}, {"id": "2", "type": "assistant"}]
    calls: list[list] = []

    def transcript(args):
        calls.append(args)
        return {"items": stored, "nextCursor": None}

    _fake(monkeypatch, {"transcript": transcript})

    assert await engine.items("thread-1") == stored
    assert calls == [["thread-1"]]


@pytest.mark.parametrize("result", [[], {"nextCursor": None}, {"items": ["text"], "nextCursor": None}])
async def test_a_transcript_of_an_unknown_shape_is_a_bad_response(monkeypatch, result):
    _fake(monkeypatch, {"transcript": result})

    with pytest.raises(engine.EngineBadResponse):
        await engine.items("thread-1")


async def _longest_loop_hold_seconds(work: asyncio.Task) -> float:
    """The longest time the event loop ran nothing else until *work* ended."""
    longest = 0.0
    while not work.done():
        started = perf_counter()
        await asyncio.sleep(0)
        longest = max(longest, perf_counter() - started)
    return longest


async def test_other_work_on_the_event_loop_goes_on_while_a_very_long_transcript_becomes_a_page(monkeypatch):
    call = {"type": "tool_call", "name": "bash", "input": {"command": "ls", "options": {"paths": ["a", "b"]}}}
    stored = [{**call, "id": str(n), "turn": f"t{n // 10}", "callId": str(n)} for n in range(50_000)]
    answer = json.dumps({"result": {"items": stored, "nextCursor": None}})
    monkeypatch.setattr(
        genai_host, "_transport", httpx.MockTransport(lambda _request: httpx.Response(200, content=answer))
    )

    async def newest_page() -> engine.TranscriptPage:
        return await asyncio.to_thread(engine.transcript_page, await engine.items(THREAD_ID))

    # The best of several rounds: a busy machine makes single ones late
    parse_seconds: list[float] = []
    hold_seconds: list[float] = []
    for _ in range(5):
        started = perf_counter()
        json.loads(answer)
        parse_seconds.append(perf_counter() - started)
        reading = asyncio.create_task(newest_page())
        hold_seconds.append(await _longest_loop_hold_seconds(reading))
        assert (await reading).items[-1] == stored[-1]

    assert min(hold_seconds) < min(parse_seconds) / 2


@pytest.mark.parametrize(
    ("code", "exception"),
    [
        ("not_found", engine.ThreadNotFound),
        ("unsupported", engine.CapabilityUnsupported),
        ("unavailable", engine.EngineUnavailable),
        ("outdated", engine.EngineOutdated),
        ("conflict", engine.EngineRejected),
        ("invalid_input", engine.EngineRejected),
        ("cursor_expired", engine.EngineRejected),
        ("client_outdated", engine.EngineRejected),
        ("unauthorized", engine.EngineRejected),
    ],
)
async def test_each_error_code_raises_its_exception(monkeypatch, code, exception):
    status = engine.ERROR_STATUS[code]
    _fake(monkeypatch, {"interrupt": (status, {"error": {"code": code, "message": "refused", "capability": "steer"}})})

    with pytest.raises(exception) as raised:
        await engine.interrupt(THREAD_ID)

    if isinstance(raised.value, engine.EngineRejected):
        assert (raised.value.status, raised.value.code) == (status, code)


async def test_a_move_asks_for_read_only_only_when_told_to(monkeypatch, tmp_path):
    fake = _fake(monkeypatch, {"moveSession": SESSION | {"status": "idle", "isReadOnly": True}})

    await engine.move_thread(THREAD_ID, tmp_path, read_only=True)
    await engine.move_thread(THREAD_ID, tmp_path)

    read_only_call = [THREAD_ID, str(tmp_path), {"readOnly": True}]
    assert fake.args_of("moveSession") == [read_only_call, [THREAD_ID, str(tmp_path)]]


@pytest.mark.parametrize(("failure", "is_unreached"), [(httpx.ConnectError, True), (httpx.ReadTimeout, False)])
async def test_a_failed_request_tells_whether_it_may_have_arrived(monkeypatch, failure, is_unreached):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise failure("no answer", request=request)

    monkeypatch.setattr(genai_host, "_transport", httpx.MockTransport(refuse))

    with pytest.raises(engine.EngineUnavailable) as raised:
        await engine.interrupt(THREAD_ID)
    assert isinstance(raised.value, engine.EngineUnreached) == is_unreached


async def test_a_dialog_pending_on_another_thread_is_refused_and_not_answered(monkeypatch):
    def pending_dialogs(args: list) -> object:
        return [{"requestId": "d1"}] if args == ["thread-2"] else []

    fake = _fake(monkeypatch, {"pendingDialogs": pending_dialogs, "answerDialog": None})

    with pytest.raises(engine.EngineRejected) as raised:
        await engine.answer_dialog(THREAD_ID, "d1", True)

    assert (raised.value.status, raised.value.code) == (404, "not_found")
    assert fake.calls == [("pendingDialogs", [THREAD_ID])]


async def test_a_change_of_harness_is_refused_and_not_sent(monkeypatch):
    fake = _fake(monkeypatch, {"getSession": SESSION, "setModel": None})

    with pytest.raises(engine.EngineRejected) as raised:
        await engine.set_model(THREAD_ID, engine.ModelRef(harness="claudeCode", model="claude-sonnet"))

    assert (raised.value.status, raised.value.code) == (400, "invalid_input")
    assert fake.calls == [("getSession", [THREAD_ID])]


async def test_context_usage_passes_the_engine_answer_through(monkeypatch):
    usage = {"usedTokens": 1200, "windowTokens": 200000}
    fake = _fake(monkeypatch, {"contextUsage": usage})

    assert await engine.context_usage(THREAD_ID) == usage
    assert fake.args_of("contextUsage") == [[THREAD_ID]]


async def test_checkpoints_are_read_through_the_engine_method(monkeypatch):
    checkpoint = {"id": "cp-1", "turn": "t1", "at": "2026-11-19T10:06:00Z"}
    fake = _fake(monkeypatch, {"checkpoints": [checkpoint]})

    [read] = await engine.checkpoints(THREAD_ID)

    assert read.model_dump(by_alias=True) == checkpoint
    assert fake.args_of("checkpoints") == [[THREAD_ID]]


async def test_fork_passes_thread_and_checkpoint_and_answers_the_new_summary(monkeypatch):
    forked = SESSION | {"id": "thread-2", "parent": THREAD_ID, "status": "idle"}
    fake = _fake(monkeypatch, {"fork": forked, "pendingDialogs": []})

    summary = await engine.fork(THREAD_ID, "cp-1")

    assert (summary.thread_id, summary.parent_thread_id, summary.status) == ("thread-2", THREAD_ID, "idle")
    assert summary.harness_session_id == "pi-session-1"
    assert fake.args_of("fork") == [[THREAD_ID, "cp-1"]]


@pytest.mark.parametrize("restore_files", [True, False])
async def test_remove_turn_tells_the_engine_whether_to_restore_files_and_answers_the_dropped_turns(monkeypatch, restore_files):
    fake = _fake(monkeypatch, {"removeTurn": ["t2", "t3"]})

    assert await engine.remove_turn(THREAD_ID, "t2", restore_files) == ["t2", "t3"]
    assert fake.args_of("removeTurn") == [[THREAD_ID, "t2", {"restoreFiles": restore_files}]]


@pytest.mark.parametrize("cost_usd", [0.25, None])
async def test_thread_usage_is_the_answer_of_one_engine_call(monkeypatch, cost_usd):
    sums = {"inputTokens": 12, "outputTokens": 20, "cacheReadTokens": 200, "cacheWriteTokens": 2, "costUsd": cost_usd}
    fake = _fake(monkeypatch, {"sessionUsage": sums})

    usage = await engine.thread_usage(THREAD_ID)

    assert usage.model_dump(by_alias=True) == sums
    assert fake.calls == [("sessionUsage", [THREAD_ID])]


@pytest.mark.parametrize(
    ("code", "exception"),
    [("outdated", engine.EngineOutdated), ("unsupported", engine.CapabilityUnsupported)],
    ids=["engine without the method", "frozen thread"],
)
async def test_thread_usage_the_engine_refuses_raises_instead_of_answering_zeros(monkeypatch, code, exception):
    _fake(monkeypatch, {"sessionUsage": (engine.ERROR_STATUS[code], {"error": {"code": code, "message": "refused"}})})

    with pytest.raises(exception):
        await engine.thread_usage(THREAD_ID)


TURN_RESULTS = {
    "t1": {"status": "completed", "usage": None},
    "t3": {"status": "interrupted"},
    "t4": {"status": "failed", "reason": "error", "message": "boom"},
}


def _turn_engine(monkeypatch, status: str) -> FakeEngine:
    answers = {"getSession": SESSION | {"status": status}, "awaitTurn": lambda args: TURN_RESULTS[args[0]]}
    return _fake(monkeypatch, answers)


async def test_a_running_threads_turn_is_not_awaited(monkeypatch):
    fake = _turn_engine(monkeypatch, status="running")

    outcomes = [await engine.turn_outcome(THREAD_ID, "t1") for _ in range(3)]

    assert outcomes == [None, None, None]
    assert fake.args_of("awaitTurn") == []


@pytest.mark.parametrize(
    ("thread_status", "turn", "outcome"),
    [
        ("idle", "t1", engine.TurnOutcome("completed")),
        ("idle", "t3", engine.TurnOutcome("interrupted")),
        ("failed", "t4", engine.TurnOutcome("failed", "boom")),
    ],
    ids=["completed", "interrupted", "failed"],
)
async def test_an_ended_turns_outcome_is_read_without_the_transcript(monkeypatch, thread_status, turn, outcome):
    fake = _turn_engine(monkeypatch, status=thread_status)

    assert await engine.turn_outcome(THREAD_ID, turn) == outcome
    assert fake.args_of("transcript") == []


async def test_the_outcome_of_an_unknown_turn_is_not_found(monkeypatch):
    unknown_turn = (404, {"error": {"code": "not_found", "message": "no turn"}})
    _fake(monkeypatch, {"getSession": SESSION | {"status": "idle"}, "awaitTurn": unknown_turn})

    with pytest.raises(engine.ThreadNotFound):
        await engine.turn_outcome(THREAD_ID, "gone")


async def test_a_turn_queued_on_an_idle_thread_has_no_outcome(monkeypatch):
    async def answer_all_but_the_turn(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["method"] == "awaitTurn":
            await asyncio.Event().wait()
        return httpx.Response(200, json={"result": SESSION | {"status": "idle"}})

    monkeypatch.setattr(genai_host, "_transport", httpx.MockTransport(answer_all_but_the_turn))
    monkeypatch.setattr(engine, "OPEN_TURN_WAIT_SECONDS", 0.1)

    assert await engine.turn_outcome(THREAD_ID, "t1") is None


def _serve_images(monkeypatch, images: dict[str, bytes]) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        image_id = request.url.path.removeprefix("/engine/images/")
        if image_id not in images:
            return httpx.Response(404, json={"error": {"code": "not_found", "message": f"no image {image_id}"}})
        return httpx.Response(200, content=images[image_id], headers={"content-type": request.url.params["mime"]})

    monkeypatch.setattr(genai_host, "_transport", httpx.MockTransport(handle))
    return requests


async def test_image_reads_the_bytes_with_their_mime_type_and_an_unknown_one_is_not_found(monkeypatch):
    requests = _serve_images(monkeypatch, {"img-1": b"\x89PNG"})

    assert await engine.image("img-1", "image/png") == b"\x89PNG"
    assert (requests[0].method, requests[0].url.params["mime"]) == ("GET", "image/png")
    with pytest.raises(engine.ThreadNotFound):
        await engine.image("img-2", "image/png")


class FakeEventSocket:
    """genai-host's event socket: sends `frames`, then records the client's frames until it closes."""

    def __init__(self, frames: list[dict]) -> None:
        self.frames = frames
        self.paths: list[str] = []
        self.client_frames: list[dict] = []

    async def handle(self, connection: ServerConnection) -> None:
        assert connection.request.headers["Authorization"] == f"Bearer {TOKEN}"
        self.paths.append(connection.request.path)
        for frame in self.frames:
            await connection.send(json.dumps(frame))
        async for message in connection:
            self.client_frames.append(json.loads(message))


async def _serve_events(monkeypatch, handler, **options):
    """Serve genai-host's event socket; closing the server waits until every connection's handler is done."""
    server = await serve(handler, "127.0.0.1", 0, **options)
    port = next(iter(server.sockets)).getsockname()[1]
    monkeypatch.setenv("GIGACHAD_GENAI_HOST_URL", f"http://127.0.0.1:{port}")
    return server


EVENTS = [
    {"cursor": "c8", "session": THREAD_ID, "at": "2026-11-19T10:06:00Z", "type": "turn.started", "turn": "t2"},
    {"cursor": "c9", "session": THREAD_ID, "at": "2026-11-19T10:07:00Z", "type": "turn.ended", "turn": "t2"},
]
LONG_CURSOR = "c" * 20_000


async def _thread_events(cursor):
    return await engine.events(THREAD_ID, cursor)


@pytest.mark.parametrize(
    ("open_stream", "cursor", "path", "client_frames"),
    [
        (_thread_events, LONG_CURSOR, f"/engine/events?session={THREAD_ID}&resume=1", [{"type": "resume", "from": LONG_CURSOR}]),
        (_thread_events, None, f"/engine/events?session={THREAD_ID}", []),
        (engine.open_all_events, LONG_CURSOR, "/engine/events?all=1&resume=1", [{"type": "resume", "from": LONG_CURSOR}]),
        (engine.open_all_events, None, "/engine/events?all=1", []),
    ],
)
async def test_a_resume_sends_its_cursor_in_the_first_frame_never_in_the_url(monkeypatch, open_stream, cursor, path, client_frames):
    genai_host_socket = FakeEventSocket(EVENTS)
    async with (
        await _serve_events(monkeypatch, genai_host_socket.handle),
        contextlib.aclosing(await open_stream(cursor)) as stream,
    ):
        received = [await anext(stream) for _ in EVENTS]

    assert received == EVENTS
    assert genai_host_socket.paths == [path]
    assert genai_host_socket.client_frames == client_frames


async def test_an_error_frame_raises_its_exception(monkeypatch):
    frames = [{"type": "error", "error": {"code": "cursor_expired", "message": "too old"}}]
    async with await _serve_events(monkeypatch, FakeEventSocket(frames).handle):
        with pytest.raises(engine.EngineRejected) as raised:
            [event async for event in await engine.events(THREAD_ID, "c0")]

    assert (raised.value.status, raised.value.code) == (410, "cursor_expired")


async def test_a_refused_connection_raises_without_url_or_cursor(monkeypatch):
    def refuse(connection, request):
        return connection.respond(HTTPStatus.REQUEST_HEADER_FIELDS_TOO_LARGE, "too large\n")

    async with await _serve_events(monkeypatch, FakeEventSocket([]).handle, process_request=refuse):
        with pytest.raises(engine.EngineUnavailable) as raised:
            await engine.events(THREAD_ID, LONG_CURSOR)

    message = str(raised.value)
    assert "431" in message
    assert "127.0.0.1" not in message and LONG_CURSOR not in message


def _extension_output(item_id: str, name: str, output: str) -> list[engine.Item]:
    call: engine.Item = {"id": f"{item_id}-call", "type": "tool_call", "callId": item_id, "name": name, "input": {}}
    result: engine.Item = {"id": item_id, "type": "tool_result", "callId": item_id, "output": output, "isError": False}
    return [call, result]


def test_only_extension_output_no_view_reads_is_emptied():
    items = [
        *_extension_output("index", "pi.entry/context-prune-index", "index"),
        *_extension_output("old", "pi.widget/subagent-async", "old"),
        *_extension_output("reply-1", "pi.widget/subagent-inspect", "first reply"),
        *_extension_output("new", "pi.widget/subagent-async", "new"),
        *_extension_output("reply-2", "pi.widget/subagent-inspect", "second reply"),
        *_extension_output("shell", "bash", "shell output"),
        *_extension_output("card", "pi.custom/factory-notice", "card"),
    ]

    sent = engine.transcript_page(items).items

    assert [item["id"] for item in sent] == [item["id"] for item in items]
    assert {item["id"]: item["output"] for item in sent if item["type"] == "tool_result"} == {
        "index": "",
        "old": "",
        "reply-1": "",
        "new": "new",
        "reply-2": "second reply",
        "shell": "shell output",
        "card": "card",
    }


def test_only_long_outputs_of_ordinary_calls_are_shortened():
    long_output = "first line\n" + "x" * engine.MAX_INLINE_OUTPUT_CHARS + "\nexit 1"
    nested = _extension_output("nested", "bash", long_output)
    nested[0]["parentCallId"] = "shell"
    with_card = _extension_output("card", "factory", long_output)
    with_card[1]["card"] = {"kind": "task"}
    items = [
        *_extension_output("shell", "bash", long_output),
        *_extension_output("short", "bash", "done"),
        *_extension_output("widget", "pi.widget/board", long_output),
        *nested,
        *with_card,
        _extension_output("unseen", "bash", long_output)[1],
    ]

    sent = engine.transcript_page(items).items

    assert [item["id"] for item in sent if "outputChars" in item] == ["shell"]
    shortened = sent[1]
    assert shortened["outputChars"] == len(long_output)
    assert str(shortened["output"]).startswith("first line\n") and str(shortened["output"]).endswith("\nexit 1")
    assert len(str(shortened["output"])) < engine.MAX_INLINE_OUTPUT_CHARS
    assert [item for item in sent if "outputChars" not in item] == [item for item in items if item["id"] != "shell"]


def test_a_result_on_another_page_than_its_call_is_shown_as_on_one_page():
    long_output = "x" * (engine.MAX_INLINE_OUTPUT_CHARS + 1)
    shell_call, shell_result = _extension_output("shell", "bash", long_output)
    old_call, old_result = _extension_output("old", "pi.widget/board", "old")
    new_call, new_result = _extension_output("new", "pi.widget/board", "new")
    filler: list[engine.Item] = [{"id": f"i{n}", "type": "assistant"} for n in range(engine.TRANSCRIPT_PAGE_ITEMS)]
    turns = {"t1": [old_call, old_result, shell_call], "t2": [shell_result, new_call, new_result, *filler]}
    stored = [{**item, "turn": turn} for turn, items in turns.items() for item in items]

    newest = engine.transcript_page(stored)
    assert newest.earlier is not None
    oldest = engine.transcript_page(stored, newest.earlier.cursor)

    pages = [*oldest.items, *newest.items]
    assert newest.items[0]["id"] == "shell"
    assert [item["id"] for item in pages] == [item["id"] for item in stored]
    assert pages == engine.transcript_page(stored, whole=True).items
    outputs = {item["id"]: item["output"] for item in pages if item["type"] == "tool_result"}
    assert (outputs["old"], outputs["new"]) == ("", "new")
    assert newest.items[0]["outputChars"] == len(long_output)
    assert len(str(outputs["shell"])) < len(long_output)


async def test_the_skill_library_is_read_from_genai_host_and_an_unknown_skill_is_none(monkeypatch):
    skill = {"name": "review", "description": None, "path": "/lib/review/SKILL.md", "directory": "/lib/review", "content": "Read it."}
    answers = {
        "/engine/skills": (200, [{"name": "review", "description": None}]),
        "/engine/skills/review": (200, skill),
        "/engine/skills/a%2Fb": (404, {"error": {"code": "not_found", "message": "no skill"}}),
    }

    def handle(request: httpx.Request) -> httpx.Response:
        status, body = answers[request.url.raw_path.decode()]
        return httpx.Response(status, json=body)

    monkeypatch.setattr(genai_host, "_transport", httpx.MockTransport(handle))

    assert await engine.skills() == [engine.SkillSummary(name="review", description=None)]
    assert await engine.skill("review") == engine.Skill.model_validate(skill)
    assert await engine.skill("a/b") is None
    assert await engine.skill(".") is None
    assert await engine.skill("..") is None


async def test_a_message_taken_back_answers_its_text_and_images(monkeypatch):
    parts = [{"type": "text", "text": "look"}, {"type": "image", "mimeType": "image/png", "data": "AQID"}]
    fake = _fake(monkeypatch, {"takeBackPending": parts})

    message = await engine.take_back_pending(THREAD_ID, "p1")

    assert message == engine.TakenBackMessage(text="look", images=[engine.MessageImage(mime_type="image/png", data="AQID")])
    assert fake.args_of("takeBackPending") == [[THREAD_ID, "p1"]]
