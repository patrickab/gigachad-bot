"""Background jobs go on after a failed run and all end when stopped."""

import asyncio
import logging

import pytest

from lib.foundation import background


async def test_a_failing_run_is_logged_and_does_not_end_its_job(caplog: pytest.LogCaptureFixture) -> None:
    run_count = 0
    has_run_again = asyncio.Event()

    async def fail_once() -> None:
        nonlocal run_count
        run_count += 1
        if run_count == 1:
            raise ValueError("broken run")
        has_run_again.set()

    jobs = background.BackgroundJobs()
    with caplog.at_level(logging.ERROR):
        jobs.start("failing", background.repeat(fail_once, 0, "The run failed"))
        await asyncio.wait_for(has_run_again.wait(), 10)
        await jobs.stop()

    assert [record.exc_info[0] for record in caplog.records if record.exc_info] == [ValueError]


def test_a_repeated_failure_of_a_subject_is_logged_once_until_it_changes_or_a_success(
    caplog: pytest.LogCaptureFixture,
) -> None:
    failures = background.FailureLog(logging.getLogger(__name__), "%s failed: %s")
    attempts = [("a", "gone"), ("a", "gone"), ("b", "gone"), ("a", "locked"), ("a", None), ("a", "locked")]

    for subject, failure in attempts:
        if failure is None:
            failures.succeeded(subject)
        else:
            failures.failed(subject, failure)

    assert caplog.messages == ["a failed: gone", "b failed: gone", "a failed: locked", "a failed: locked"]


@pytest.mark.parametrize(("retry_seconds", "pauses"), [(None, [5, 5]), (65, [5, 65])])
async def test_the_pause_after_a_failed_run(
    monkeypatch: pytest.MonkeyPatch, retry_seconds: float | None, pauses: list[float]
) -> None:
    outcomes = iter([None, ValueError("broken run")])
    paused: list[float] = []

    async def run() -> None:
        if failure := next(outcomes):
            raise failure

    async def pause(seconds: float) -> None:
        paused.append(seconds)
        if len(paused) == len(pauses):
            raise asyncio.CancelledError

    monkeypatch.setattr(background.asyncio, "sleep", pause)
    with pytest.raises(asyncio.CancelledError):
        await background.repeat(run, 5, "The run failed", retry_seconds)

    assert paused == pauses


async def test_stopping_ends_every_job_also_one_that_is_midway() -> None:
    is_midway, is_pausing = asyncio.Event(), asyncio.Event()
    ended: list[str] = []

    async def work_without_end() -> None:
        is_midway.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)  # an ending that takes a moment is waited for
            ended.append("midway")

    async def run_and_pause() -> None:
        is_pausing.set()

    async def pausing_job() -> None:
        try:
            await background.repeat(run_and_pause, 3600, "The run failed")
        finally:
            ended.append("pausing")

    jobs = background.BackgroundJobs()
    jobs.start("midway", background.repeat(work_without_end, 3600, "The run failed"))
    jobs.start("pausing", pausing_job())
    await asyncio.wait_for(asyncio.gather(is_midway.wait(), is_pausing.wait()), 10)

    await jobs.stop()

    assert sorted(ended) == ["midway", "pausing"]
