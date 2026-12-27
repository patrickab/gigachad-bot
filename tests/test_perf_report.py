"""What the two commands over performance records conclude: `perf/report.py` and `perf/follow.py`."""

from datetime import date, datetime, timedelta
import json
from pathlib import Path
import socket

import pytest

from perf import follow, report, store

DAY = date(2026, 1, 8)
DAY_BEFORE = date(2026, 1, 7)
RANGE = ["--from", DAY.isoformat(), "--to", DAY.isoformat()]


@pytest.fixture(autouse=True)
def agent_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GIGACHAD_PERF_DIR", str(tmp_path / "perf"))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "agent"))
    return tmp_path / "agent"


def write_records(day: date, name: str, times_ms: list[float], hour: int = 10, process: str = "backend", **fields: object) -> None:
    """Write one record per time, a second apart, from `hour` on."""
    start = datetime(day.year, day.month, day.day, hour)
    record = {"instance": "dev", "commit": "aaaaaaaaaaaa", "area": "http.request", "name": name, "outcome": "ok"}
    lines = [
        json.dumps({"at": f"{(start + timedelta(seconds=index)).isoformat()}.000Z", "ms": ms} | record | fields)
        for index, ms in enumerate(times_ms)
    ]
    path = store.raw_day_dir(day) / f"{process}-1-abcd.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        file.write("\n".join(lines) + "\n")


def write_machine_samples(agent_dir: Path, day: date, hour: int, stalled_share: float) -> None:
    path = agent_dir / "factory/run-facts/machine/samples" / f"{day}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = [
        {
            "fact": "machine_sample",
            "at": f"{day}T{hour:02}:00:{second:02}.500Z",
            "cpuStalledShare": stalled_share,
            "heavy": None,
            "machine": socket.gethostname(),
        }
        for second in range(0, 60, 10)
    ]
    with path.open("a") as file:
        file.writelines(json.dumps(sample) + "\n" for sample in samples)


def printed_tables(capsys: pytest.CaptureFixture[str], *arguments: str) -> list[list[str]]:
    """Run the report and return the lines below each table's column names."""
    report.main([*RANGE, *arguments])
    _, *tables = capsys.readouterr().out.strip().split("\n\n")
    return [table.split("\n")[1:] for table in tables]


def names_in(table: list[str]) -> list[str]:
    return [line.split()[1] for line in table]


def test_bottlenecks_are_ordered_by_total_and_by_p95(capsys) -> None:
    write_records(DAY, "frequent", [10] * 100)
    write_records(DAY, "slow", [90] * 6)
    # A record that stands for many events adds its sum to the total and is no slow event.
    write_records(DAY, "summed", [5000], count=1000)
    write_records(DAY, "summed", [1] * 5)
    # One slow event is no p95 to lead the table with.
    write_records(DAY, "once", [400])

    by_total, by_p95 = printed_tables(capsys)

    assert names_in(by_total) == ["summed", "frequent", "slow", "once"]
    assert names_in(by_p95) == ["slow", "frequent", "summed", "once"]
    assert "1,005" in by_total[0]


def test_model_time_and_benchmarks_stand_apart_from_the_apps_own_time(capsys) -> None:
    write_records(DAY, "route", [10] * 5)
    write_records(DAY, "opus", [60_000] * 5, area="model.request")
    write_records(DAY, "variant", [70_000] * 5, area="bench.search")
    write_records(DAY, "message", [None], area="ws.sent", bytes=7, count=3)

    tables = printed_tables(capsys)

    assert [names_in(table) for table in tables] == [["route"], ["route"], ["opus"], ["variant"], ["message"]]


def test_previews_and_agents_browsers_show_only_when_asked_for(capsys) -> None:
    instances = ["production", "dev", "preview", "agent"]
    for instance in instances:
        write_records(DAY, f"of-{instance}", [10] * 5, instance=instance, trace="trace-of-click")

    def shown_instances(*arguments: str) -> tuple[set[str], bool]:
        report.main([*RANGE, *arguments])
        text = capsys.readouterr().out
        return {instance for instance in instances if f"of-{instance}" in text}, "without instances preview and agent" in text

    assert shown_instances() == ({"production", "dev"}, True)
    assert [shown_instances("--instance", instance) for instance in instances] == [({instance}, False) for instance in instances]
    assert shown_instances("--trace", "trace-of-click") == (set(instances), False)


def test_a_followed_figure_leaves_out_previews_and_agents_browsers(capsys) -> None:
    write_records(DAY, "route", [10] * 5)
    write_records(DAY, "route", [900] * 5, instance="agent")
    asked = [*RANGE, "--area", "http.request", "--name", "route"]

    follow.main(asked)
    figure_of_user = capsys.readouterr().out
    follow.main([*asked, "--instance", "agent"])
    figure_of_agents = capsys.readouterr().out

    assert "without instances preview and agent" in figure_of_user
    assert "10 ms" in figure_of_user and "900 ms" in figure_of_agents


def test_the_longest_waits_of_the_user_lead_and_the_browsers_other_records_stay_out(capsys) -> None:
    write_records(DAY, "route", [10] * 5)
    write_records(DAY, "open_session.first", [900] * 5, area="browser.interaction", detail={"request_ms": 90})
    write_records(DAY, "session", [5000] * 5, area="browser.long_frame")

    waits, *others = printed_tables(capsys)

    assert [line.split() for line in waits] == [
        ["open_session.first", "5", "900", "ms", "900", "ms", "-", "90%", "10%", "0%", "0%", "0%"]
    ]
    assert [names_in(table) for table in others] == [["route"], ["route"]]


def test_a_full_report_stays_short(capsys, agent_dir) -> None:
    write_machine_samples(agent_dir, DAY, hour=10, stalled_share=0.9)
    for index in range(20):
        for area in ("http.request", "model.request", "bench.search"):
            write_records(DAY, f"name-{index}", [10] * 5, area=area)
        write_records(DAY, f"name-{index}", [None], area="ws.sent", bytes=7)
        write_records(DAY, f"name-{index}", [10] * 5, area="browser.interaction")

    report.main(RANGE)

    assert len(capsys.readouterr().out.splitlines()) <= 42


@pytest.mark.parametrize("arguments", [[], ["--against-commit", "aaaaaaa"]], ids=["earlier period", "named commit"])
def test_figures_are_compared_with_earlier_ones(capsys, arguments) -> None:
    write_records(DAY_BEFORE, "route", [100] * 5)
    write_records(DAY_BEFORE - timedelta(days=1), "route", [100] * 5, commit="cccccccccccc")
    write_records(DAY, "route", [150] * 5, commit="bbbbbbbbbbbb")
    write_records(DAY, "new", [150] * 5, commit="bbbbbbbbbbbb")

    [by_total, _] = printed_tables(capsys, *arguments)

    changes = {line.split()[1]: line.count("+50%") for line in by_total}
    is_total_compared = not arguments
    assert changes == {"route": 3 if is_total_compared else 2, "new": 0}


def test_bytes_are_compared_per_event(capsys) -> None:
    write_records(DAY_BEFORE, "page", [None], area="bench.bundle_size", bytes=1_000)
    write_records(DAY, "page", [None] * 3, area="bench.bundle_size", bytes=2_000, commit="bbbbbbbbbbbb")

    [[page]] = printed_tables(capsys, "--against-commit", "aaaaaaa")
    summaries = store.scan_summary(DAY_BEFORE, DAY).collect()
    steps = follow.follow_figure(summaries, "bytes-per-event", by_week=False, end=DAY)

    assert "+100%" in page
    assert [(step.period.value, step.jump_commits) for step in steps] == [(1_000, None), (2_000, ["bbbbbbbbbbbb"])]


def test_routes_show_their_share_of_not_modified_answers(capsys) -> None:
    write_records(DAY, "route", [10] * 3)
    write_records(DAY, "route", [1], outcome="not_modified")
    write_records(DAY, "status", [10], area="child.git")

    [routes, _] = printed_tables(capsys, "--area", "http.request")
    everything, _ = printed_tables(capsys)

    assert ["25%" in line for line in routes] == [True]
    assert not any("25%" in line for line in everything)


def test_a_figure_that_is_slow_only_on_a_loaded_machine_is_marked(agent_dir) -> None:
    write_machine_samples(agent_dir, DAY, hour=10, stalled_share=0.01)
    write_machine_samples(agent_dir, DAY, hour=11, stalled_share=0.8)
    for hour, slowed_ms in ((10, 20), (11, 200)):
        write_records(DAY, "slowed", [slowed_ms] * 10, hour=hour)
        write_records(DAY, "always slow", [200] * 10, hour=hour)

    samples = report.read_machine_samples(DAY, DAY)
    figures = report.measure_groups(store.scan_records(DAY, DAY), samples).sort("name")

    assert samples["is_loaded"].to_list() == [False] * 6 + [True] * 6
    assert figures.select("name", "p95", "unloaded_p95", "is_slow_under_load").rows() == [
        ("always slow", 200, 200, False),
        ("slowed", 200, 20, True),
    ]


def test_a_trace_shows_its_records_of_all_processes_in_the_order_they_started(capsys) -> None:
    # The request ends last but contains the others.
    write_records(DAY, "route", [900], trace="trace-of-click")
    write_records(DAY, "status", [100], area="child.git", trace="trace-of-click")
    write_records(DAY, "prompt", [500], area="pi.call", process="pi-service", trace="trace-of-click")
    write_records(DAY, "unrelated", [500], trace="another-trace")

    [records] = printed_tables(capsys, "--trace", "trace-of-click")

    assert [line.split()[2:5] for line in records] == [
        ["backend", "http.request", "route"],
        ["pi-service", "pi.call", "prompt"],
        ["backend", "child.git", "status"],
    ]


def jumps(*, figure: str = "p95", by_week: bool = False, end: date = DAY) -> dict[date, list[str]]:
    summaries = store.scan_summary(DAY_BEFORE - timedelta(days=10), end).collect()
    steps = follow.follow_figure(summaries, figure, by_week=by_week, end=end)
    return {step.period.start: step.jump_commits for step in steps if step.jump_commits is not None}


def test_a_jump_is_attributed_to_the_commit_that_is_slow() -> None:
    write_records(DAY_BEFORE, "route", [100] * 50)
    write_records(DAY, "route", [100] * 5)
    write_records(DAY, "route", [300] * 50, commit="bbbbbbbbbbbb")
    write_records(DAY, "route", [100] * 5, commit="cccccccccccc")

    assert jumps() == {DAY: ["bbbbbbbbbbbb"]}


def test_a_commit_that_came_late_on_a_day_is_named_for_the_jump_of_the_next() -> None:
    write_records(DAY_BEFORE, "route", [100] * 50)
    write_records(DAY_BEFORE, "route", [300] * 2, commit="bbbbbbbbbbbb")
    write_records(DAY, "route", [300] * 50, commit="bbbbbbbbbbbb")

    assert jumps() == {DAY: ["bbbbbbbbbbbb"]}


@pytest.mark.parametrize("figure", ["p95", "bytes-per-event"])
def test_a_jump_without_a_new_commit_blames_none(figure) -> None:
    write_records(DAY_BEFORE, "route", [100] * 50, bytes=1_000)
    write_records(DAY, "route", [300] * 50, bytes=2_000)

    assert jumps(figure=figure) == {DAY: []}


def test_a_sum_of_a_week_that_is_cut_off_is_no_jump() -> None:
    monday = date(2025, 12, 29)
    write_records(monday, "route", [100] * 50)
    write_records(DAY, "route", [100] * 5)
    sunday = date(2026, 1, 11)

    assert jumps(figure="count", by_week=True) == {}
    assert jumps(figure="count", by_week=True, end=sunday) == {date(2026, 1, 5): []}


@pytest.mark.parametrize(
    "command",
    [
        lambda: report.main([]),
        lambda: report.main(["--against-commit", "aaaaaaa"]),
        lambda: report.main(["--trace", "trace-of-click"]),
        lambda: follow.main(["--area", "http.request", "--name", "route"]),
    ],
    ids=["report", "against commit", "trace", "follow"],
)
def test_an_empty_folder_answers_in_words(capsys, command) -> None:
    command()

    assert "No performance records" in capsys.readouterr().out
