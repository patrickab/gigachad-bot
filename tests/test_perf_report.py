"""What the two commands over performance records conclude: `perf.report` and `perf.follow`."""

from collections.abc import Sequence
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import socket

import pytest

from perf import follow, report, report_parts, store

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


def write_record_at(at: str, process: str = "backend", **fields: object) -> None:
    """Write one record of a UTC time like `2026-01-08T10:00:00.000`."""
    record = {"at": f"{at}Z", "instance": "dev", "commit": "aaaaaaaaaaaa", "area": "http.request", "name": "route"}
    path = store.raw_day_dir(date.fromisoformat(at[:10])) / f"{process}-1-abcd.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        file.write(json.dumps(record | fields) + "\n")


def write_machine_record(at: str, stalled_share: float = 0.0, agents: Sequence[dict] = (), instance: str = "dev") -> None:
    detail = {
        "interval_ms": 10_000,
        "cores": 16,
        "load_1m": 21.5,
        "cpu_busy_ms": 120_000,
        "cpu_stalled_share": stalled_share,
        "memory_total_bytes": 64_000_000_000,
        "kinds": [
            {"kind": "git", "processes": 3, "cpu_ms": 5_000, "rss_bytes": 30_000_000},
            {"kind": "gates", "processes": 40, "cpu_ms": 80_000, "rss_bytes": 9_000_000_000, "read_bytes": 4_000_000},
        ],
        "busiest_outside": [{"program": "firefox", "processes": 12, "cpu_ms": 9_000, "rss_bytes": 2_000_000_000}],
        "agents": list(agents),
    }
    write_record_at(at, area="sample.machine", name="machine", instance=instance, detail=detail)


def printed(capsys: pytest.CaptureFixture[str], *arguments: str) -> str:
    report.main(arguments)
    return capsys.readouterr().out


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


@pytest.mark.parametrize("figure", ["total", "bytes", "bytes-per-event"])
def test_a_followed_sum_of_zero_is_shown_and_a_day_without_values_is_a_gap(figure) -> None:
    write_records(DAY_BEFORE, "route", [0] * 5, bytes=0)
    write_records(DAY, "route", [None] * 5)
    summaries = store.scan_summary(DAY_BEFORE, DAY).collect()

    steps = follow.follow_figure(summaries, figure, by_week=False, end=DAY)

    assert [step.period.value for step in steps] == [0, None]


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
    figures = report_parts.measure_groups(store.scan_records(DAY, DAY), samples).sort("name")

    assert samples["is_loaded"].to_list() == [False] * 6 + [True] * 6
    assert figures.select("name", "p95", "unloaded_p95", "is_slow_under_load").rows() == [
        ("always slow", 200, 200, False),
        ("slowed", 200, 20, True),
    ]


@pytest.mark.parametrize("sources", [["records"], ["factory"], ["records", "factory"]], ids=" and ".join)
def test_the_load_mark_works_from_the_samples_of_either_source(capsys, agent_dir, sources) -> None:
    # With both, each source covers one of the two hours in which the machine was loaded.
    for hour, source in ((11, sources[0]), (12, sources[-1])):
        if source == "factory":
            write_machine_samples(agent_dir, DAY, hour=hour, stalled_share=0.8)
        else:
            for second in (5, 15):
                write_machine_record(f"{DAY}T{hour}:00:{second:02}.000", stalled_share=0.8, instance="preview")
        write_records(DAY, "slowed", [200] * 10, hour=hour)
    write_records(DAY, "slowed", [20] * 10)

    [by_total, _] = printed_tables(capsys, "--instance", "dev")

    assert "mainly under load, else p95 20 ms" in by_total[0]


def test_samples_count_only_when_their_area_is_asked_for(capsys) -> None:
    write_records(DAY_BEFORE, "route", [10] * 5)
    write_records(DAY, "route", [10] * 5)
    for day in (DAY_BEFORE, DAY):
        write_machine_record(f"{day}T10:00:08.000")
        write_record_at(f"{day}T10:00:08.000", area="sample.loop", name="backend", detail={"interval_ms": 10_000, "max_lag_ms": 4})

    everything = printed(capsys, *RANGE)
    samples = printed(capsys, *RANGE, "--area", "sample")

    assert ": 5 events" in everything and "5 events on 1 days" in everything and "sample." not in everything
    assert ": 2 samples" in samples and "sample.machine" in samples and "sample.loop" in samples


@pytest.mark.parametrize(
    ("ended_at", "sampled_at", "is_covered"),
    [
        ("2026-01-08T10:00:00.000", "2026-01-08T10:00:15.000", True),
        ("2026-01-08T10:00:00.000", "2026-01-08T10:00:15.001", False),
        ("2026-01-08T10:00:00.000", "2026-01-08T09:59:59.999", False),
        ("2026-01-08T23:59:58.000", "2026-01-09T00:00:06.000", True),
    ],
    ids=["at the reach", "beyond the reach", "sample before the end", "sample on the next day"],
)
def test_an_event_is_shown_with_the_sample_that_covers_its_end(capsys, ended_at, sampled_at, is_covered) -> None:
    write_record_at(ended_at, ms=30_000, trace="trace-of-click")
    write_machine_record(sampled_at, stalled_share=0.42, instance="production")

    slowest = printed(capsys, *RANGE, "--slowest", "--instance", "dev").splitlines()[-1]
    trace = printed(capsys, *RANGE, "--trace", "trace-of-click")

    assert ("75%" in slowest and "42%" in slowest and "gates 8.0 cores" in slowest) == is_covered
    assert slowest.endswith("no sample") != is_covered
    assert ("cpu stalled 42%" in trace) == is_covered
    assert ("no sample within 15 s" in trace) != is_covered


def test_the_first_of_two_samples_in_reach_covers_an_event(capsys) -> None:
    write_record_at("2026-01-08T10:00:00.000", ms=30_000)
    write_machine_record("2026-01-08T10:00:12.000", stalled_share=0.9)
    write_machine_record("2026-01-08T10:00:02.000", stalled_share=0.1)

    assert " 10% " in printed(capsys, *RANGE, "--slowest").splitlines()[-1]


def test_the_slowest_single_events_of_the_selection_come_first(capsys) -> None:
    write_records(DAY, "route", [20, 900, 300])
    write_records(DAY, "summed", [5_000], count=100)
    write_records(DAY, "other", [7_000], area="child.git")

    [events] = printed_tables(capsys, "--slowest", "--area", "http.request")

    assert [line.split()[:5] for line in events] == [
        ["2026-01-08", "11:00:01", "CET", "900", "ms"],
        ["2026-01-08", "11:00:02", "CET", "300", "ms"],
        ["2026-01-08", "11:00:00", "CET", "20", "ms"],
    ]


@pytest.mark.parametrize(
    ("moment", "utc_time"),
    [
        ("2026-01-08 11:00", "2026-01-08T10:00:00.000"),
        ("2026-07-08 12:00:00", "2026-07-08T10:00:00.000"),
        ("2026-07-08 00:30", "2026-07-07T22:30:00.000"),
    ],
    ids=["winter", "summer", "the day before in UTC"],
)
def test_a_moment_is_read_as_berlin_time(capsys, moment, utc_time) -> None:
    write_machine_record(utc_time)
    # It ended after the moment, and it ran at it.
    write_record_at(utc_time.replace("00.000", "40.000"), name="long", ms=60_000)
    write_record_at(utc_time.replace("00.000", "40.000"), name="later", ms=1_000)

    text = printed(capsys, "--at", moment)

    assert "75% of 16 cores busy" in text and "firefox" in text
    assert "long" in text and "later" not in text
    assert f"What ran at {moment}" in text


def test_a_moment_joins_the_role_and_the_state_of_an_agent(capsys) -> None:
    sampled_agents = [
        {"id": "id-of-both", "role": "coder", "cpu_ms": 20_000, "rss_bytes": 400_000_000},
        {"role": "session", "cpu_ms": 0, "rss_bytes": 100_000_000},
    ]
    write_machine_record("2026-01-08T10:00:02.000", agents=sampled_agents)
    for second, state in ((9, "tools"), (14, "idle")):
        states = [{"id": "id-of-both", "state": state}, {"id": "id-of-service", "state": "writing"}]
        detail = {"interval_ms": 10_000, "agents": states}
        write_record_at(f"2026-01-08T10:00:{second:02}.000", "pi-service", area="sample.agents", name="pi-service", detail=detail)

    text = printed(capsys, "--at", "2026-01-08 11:00")

    [agents] = [section.splitlines()[2:] for section in text.split("\n\n") if section.startswith("Agents")]
    assert [" ".join(line.split()) for line in agents] == [
        "id-of-both coder tool running 2.0 cores 400.0 MB",
        "- session - 0.0 cores 100.0 MB",
        "id-of-service - streaming - -",
    ]


def test_a_moment_without_a_sample_says_so_and_still_shows_its_events(capsys) -> None:
    write_record_at("2026-01-08T10:00:05.000", ms=9_000)

    text = printed(capsys, "--at", "2026-01-08 11:00")

    assert "Machine: no sample within 15 s" in text
    assert "9.0 s  http.request  route" in text


def test_a_time_the_clock_skipped_in_spring_is_refused(capsys) -> None:
    with pytest.raises(SystemExit):
        report.main(["--at", "2026-03-29 02:30"])

    assert "does not exist in Europe/Berlin" in capsys.readouterr().err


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
        lambda: report.main(["--at", "2026-01-08 11:00"]),
        lambda: report.main(["--slowest"]),
        lambda: follow.main(["--area", "http.request", "--name", "route"]),
    ],
    ids=["report", "against commit", "trace", "moment", "slowest", "follow"],
)
def test_an_empty_folder_answers_in_words(capsys, command) -> None:
    command()

    assert "No performance records" in capsys.readouterr().out
