/** What a session's look answers (`lookNotices`) over records on disk, at a set time; no notifier. */
import { afterEach, expect, setSystemTime } from "bun:test";
import { join } from "node:path";
import { caseDir, caseTests, fakeRecord, runnerHolding, TASK_ENTRY, taskId, useCoreFixture, writeSession } from "../task/core-test-kit.ts";
import { taskLockPath, writeTask, type TaskRecord } from "../task/tasks.ts";
import { lookNotices } from "./notice-look.ts";
import { BLOCK_GROUP_WINDOW_MS } from "./notify.ts";

useCoreFixture();
const test = caseTests();
afterEach(() => void setSystemTime());

const ORIGIN = "session-a";
const BLOCKED_AT = Date.parse("2026-01-01T00:10:00.000Z");
const WINDOW_END = BLOCKED_AT + BLOCK_GROUP_WINDOW_MS;

const lookAt = (time: number) => {
  setSystemTime(time);
  const skip = { tasks: new Set<string>(), waves: new Set<string>(), peers: new Set<string>(), scouts: new Set<string>() };
  return lookNotices({ origin: ORIGIN, repo: null, lastTurnAt: null, skip }, () => []);
};

/** Task `n` of `ORIGIN` whose session holds `entries` after its start. */
async function taskWith(n: number, entries: object[]): Promise<TaskRecord> {
  const record = { ...fakeRecord(taskId(n), caseDir), origin: ORIGIN };
  await writeTask(record);
  writeSession(record, [TASK_ENTRY, ...entries]);
  return record;
}

const entry = (customType: string, data: object, time: number) => ({ type: "custom", customType, timestamp: new Date(time).toISOString(), data });

/** A task blocked by the cause every blocked task here shares. */
const blockedTask = (n: number, time: number) =>
  taskWith(n, [
    entry("factory-merge", { ok: false, commit: null, error: "the target is gone", depsSynced: false }, time),
    entry("factory-state", { state: "blocked", round: 1, reason: "merge_failed" }, time),
  ]);

test("a held group of blocked tasks is answered with the time its window ends, and a look at that time delivers it once", async () => {
  const blocked = [await blockedTask(1, BLOCKED_AT), await blockedTask(2, BLOCKED_AT + 60_000)];
  const working = await taskWith(3, [entry("factory-state", { state: "running", round: 1, reason: "start" }, BLOCKED_AT)]);
  const runner = await runnerHolding(taskLockPath(working.id), working.sessionId, { ...process.env, FAKE_RUNNER_END: join(caseDir, "runner-end") });
  try {
    const held = await lookAt(WINDOW_END - 1);
    expect([held.notices, held.lookAgainAt]).toEqual([[], new Date(WINDOW_END).toISOString()]);

    const due = await lookAt(WINDOW_END);
    expect([due.notices.length, due.lookAgainAt]).toEqual([1, null]);
    for (const { id } of blocked) expect(due.notices[0].card.title).toContain(id.slice(0, 8));

    const later = await lookAt(WINDOW_END + 1);
    expect([later.notices, later.lookAgainAt]).toEqual([[], null]);
  } finally {
    runner.kill();
    await runner.exited;
  }
});
