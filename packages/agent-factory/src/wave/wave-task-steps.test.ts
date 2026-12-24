/** An orchestrator names a task of its wave by key as `id`; a message to a pending wave task is queued and delivered at its start. */
import { expect } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { callAction } from "../core.ts";
import { callFactoryTool } from "../actions/factory-tool.ts";
import { caseDir, caseTests, fakeRecord, git, makeRepo, prompts, runnerEnded, runnerHolding, taskEntry, taskId, until, useCoreFixture, waveId } from "../task/core-test-kit.ts";
import { stopRunners } from "../task/launch.ts";
import { listTasks, tasksDir, writeTask } from "../task/tasks.ts";
import { findTask } from "./wave-task-steps.ts";
import { startWaveTasks } from "./wave-task-start.ts";
import { appendWaveEvent, createWave, liveWaveRunners, readWave, waveLockPath } from "./wave-store.ts";

useCoreFixture();

const test = caseTests();

/** A building wave of one pending task `a`, its runner's lock held by a stand-in so a poke starts none; `release` ends it. */
async function waveOfPendingTask(n: number): Promise<{ wave: string; taskId: string; release: () => Promise<void> }> {
  const repo = makeRepo(true, `repo-${n}`);
  const branch = `main-plan-k${n}`;
  git(repo, "branch", branch);
  const wave = waveId(6, n);
  await createWave({ id: wave, repo, tag: `plan/k${n}`, plan: null, title: "feat: Wave", request: "r", branch, target: "main", base: git(repo, "rev-parse", "main"), origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
  const task = taskEntry("a");
  await appendWaveEvent(wave, { kind: "tasks", tasks: [task] });
  const runnerEnd = join(caseDir, `runner-end-${n}`);
  const waveRunner = await runnerHolding(waveLockPath(wave), wave, { ...process.env, FAKE_RUNNER_END: runnerEnd });
  await until(async () => (await liveWaveRunners(wave)).length === 1);
  const release = async () => {
    writeFileSync(runnerEnd, "");
    await waveRunner.exited;
  };
  return { wave, taskId: task.id, release };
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

test("a message to a pending wave task is queued, then delivered to the task once it starts", async () => {
  const { wave, release } = await waveOfPendingTask(2);
  try {
    const answer = (await callAction("tasks.message", { wave, key: "a", text: "mind the cache" })) as { queued?: boolean };
    expect(answer.queued).toBe(true);
    expect(await startWaveTasks(wave)).toEqual(["a"]);
    await until(() => prompts().includes("From the supervisor:\nmind the cache"));
    expect((await readWave(wave)).fold.tasks[0].messages).toEqual([]);
  } finally {
    for (const record of await listTasks()) {
      await stopRunners(record);
      await until(() => runnerEnded(record));
    }
    await release();
  }
}, 30_000);
