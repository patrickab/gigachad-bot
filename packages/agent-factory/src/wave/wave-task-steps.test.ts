/**
 * The steps of a wave's task (`wave-task-steps.ts`): named by key or id, a message queued while it is pending, the order
 * kept when it is cancelled pending, and its removal once its wave merged.
 */
import { expect } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { callAction } from "../core.ts";
import { callFactoryTool } from "../actions/factory-tool.ts";
import { caseTests, git, until } from "../base/base-test-kit.ts";
import { caseDir, fakeRecord, makeRepo, messagesTaken, runnerEnded, runnerHolding, taskEntry, taskId, useCoreFixture, waveId, writeRestingTask } from "../task/core-test-kit.ts";
import { stopRunners } from "../task/launch.ts";
import { listTasks, tasksDir, writeTask } from "../task/tasks.ts";
import type { WaveTaskEntry } from "./wave-record.ts";
import { findTask } from "./wave-task-steps.ts";
import { startWaveTasks } from "./wave-task-start.ts";
import { appendWaveEvent, createWave, liveWaveRunners, readWave, waveLockPath } from "./wave-store.ts";
import { useInProcessAgents } from "./in-process-agents-test-kit.ts";

const agents = useInProcessAgents();
useCoreFixture();

const test = caseTests();

/** A building wave of pending `tasks`, its runner's lock held by a stand-in so a poke starts none; `release` ends it. */
async function waveOfPendingTasks(n: number, tasks: WaveTaskEntry[]): Promise<{ repo: string; branch: string; wave: string; release: () => Promise<void> }> {
  const repo = makeRepo(true, `repo-${n}`);
  const branch = `main-plan-k${n}`;
  git(repo, "branch", branch);
  const wave = waveId(6, n);
  await createWave({ id: wave, repo, tag: `plan/k${n}`, plan: null, title: "feat: Wave", request: "r", branch, target: "main", base: git(repo, "rev-parse", "main"), origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
  await appendWaveEvent(wave, { kind: "tasks", tasks });
  const runnerEnd = join(caseDir, `runner-end-${n}`);
  const waveRunner = await runnerHolding(waveLockPath(wave), wave, { ...process.env, FAKE_RUNNER_END: runnerEnd });
  await until(async () => (await liveWaveRunners(wave)).length === 1);
  const release = async () => {
    writeFileSync(runnerEnd, "");
    await waveRunner.exited;
  };
  return { repo, branch, wave, release };
}

/** `waveOfPendingTasks` with the one task `a`. */
async function waveOfPendingTask(n: number): Promise<{ wave: string; taskId: string; release: () => Promise<void> }> {
  const task = taskEntry("a");
  return { ...(await waveOfPendingTasks(n, [task])), taskId: task.id };
}

test("an orchestrator's tasks.update names its wave's task by its key or an id prefix as id", async () => {
  const { wave, taskId, release } = await waveOfPendingTask(1);
  try {
    for (const id of ["a", taskId.slice(0, 8)]) {
      const title = `feat: Renamed by ${id}`;
      await callFactoryTool({ action: "tasks.update", id, title }, "orchestrator", { wave });
      expect((await readWave(wave)).fold.tasks[0].title).toBe(title);
    }
  } finally {
    await release();
  }
});

test("a task is found by its id or a unique prefix; an ambiguous prefix, an unknown and an empty id are refused", async () => {
  const [first, second] = [fakeRecord(taskId(1), "/repo"), fakeRecord(taskId(2), "/repo")];
  await writeTask(first);
  await writeTask(second);
  const invalidId = taskId(3);
  writeFileSync(join(tasksDir(), `${invalidId}.json`), "{");

  for (const id of [first.id, ` ${first.id} `, first.id.slice(0, 8)]) expect(await findTask(id)).toEqual(first);
  await expect(findTask("abc")).rejects.toMatchObject({ code: "invalid", message: expect.stringContaining(`matches 2 tasks (${first.id}, ${second.id})`) });
  for (const id of [taskId(4), invalidId, "ffff"]) await expect(findTask(id)).rejects.toMatchObject({ code: "not_found" });
  await expect(findTask(" ")).rejects.toMatchObject({ code: "invalid" });
});

test("cancelling a pending task hands the open tasks it waited for to the tasks that waited for it", async () => {
  const cases: { isXCancelled: boolean; afterOfZ: string[] }[] = [
    { isXCancelled: false, afterOfZ: ["x", "w"] },
    { isXCancelled: true, afterOfZ: ["w"] },
  ];
  for (const [index, { isXCancelled, afterOfZ }] of cases.entries()) {
    const x = taskEntry("x", ["w"]);
    const { repo, wave, release } = await waveOfPendingTasks(3 + index, [taskEntry("w"), x, taskEntry("y", ["x", "w"]), taskEntry("z", ["y", "w"])]);
    try {
      if (isXCancelled) {
        const { sessionId } = await writeRestingTask(repo, "cancelled", { id: x.id, wave });
        await appendWaveEvent(wave, { kind: "task", key: "x", taskId: x.id, sessionId });
      }
      await callAction("tasks.cancel", { wave, key: "y" });
      expect((await readWave(wave)).fold.tasks.find((task) => task.key === "z")!.after).toEqual(afterOfZ);
    } finally {
      await release();
    }
  }
});

test("a done task of a wave merged as a squash is removed without force and drops no work", async () => {
  const task = taskEntry("a");
  const { repo, branch, wave, release } = await waveOfPendingTasks(5, [task]);
  try {
    const record = await writeRestingTask(repo, "done", { id: task.id, wave });
    await appendWaveEvent(wave, { kind: "task", key: "a", taskId: task.id, sessionId: record.sessionId });
    git(repo, "checkout", "--quiet", record.branch);
    git(repo, "commit", "--quiet", "--allow-empty", "-m", "feat: the task's own commit");
    git(repo, "checkout", "--quiet", "main");
    git(repo, "branch", "-D", branch);
    await appendWaveEvent(wave, { kind: "stage", stage: "merged", reason: null });
    expect(await callAction("tasks.remove", { id: task.id })).toEqual({ removed: task.id, dropped: null });
  } finally {
    await release();
  }
});

test("a message to a pending wave task is queued, then delivered to the task once it starts", async () => {
  agents.isolated();
  const { wave, release } = await waveOfPendingTask(2);
  try {
    const answer = (await callAction("tasks.message", { wave, key: "a", text: "mind the cache" })) as { queued?: boolean };
    expect(answer.queued).toBe(true);
    expect(await startWaveTasks(wave)).toEqual(["a"]);
    await until(async () => (await messagesTaken((await listTasks())[0])).includes("From the supervisor:\nmind the cache"));
    expect((await readWave(wave)).fold.tasks[0].messages).toEqual([]);
  } finally {
    for (const record of await listTasks()) {
      await stopRunners(record);
      await until(() => runnerEnded(record));
    }
    await release();
  }
}, 30_000);
