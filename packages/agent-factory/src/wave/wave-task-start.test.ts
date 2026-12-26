/** Starting a wave's tasks (`wave-task-start.ts`), over the fixture of `core-test-kit.ts`. */
import { describe, expect } from "bun:test";
import { mkdirSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { caseTests, git, until } from "../base/base-test-kit.ts";
import { caseDir, fakeRecord, makeRepo, spec, taskEntry, taskId, taskOf, useCoreFixture, waveId, writeRestingTask } from "../task/core-test-kit.ts";
import { getWave, stubTaskRunners } from "../actions/actions-test-kit.ts";
import { pendingMessages } from "../agents/message-client.ts";
import { messageData, postAddress } from "../agents/messages.ts";
import { callAction } from "../core.ts";
import { unlockFile } from "../base/lock.ts";
import { installStandInRunners } from "./stand-in-runners-test-kit.ts";
import { readAgentRecords } from "../agents/agent-runs.ts";
import { useInProcessAgents } from "./in-process-agents-test-kit.ts";
import { startWaveTasks } from "./wave-task-start.ts";
import { listTasks, writeTask } from "../task/tasks.ts";
import { appendWaveEvent, createWave, lockWave, readWave, waveLockPath } from "./wave-store.ts";

const agents = useInProcessAgents();
useCoreFixture();

const test = caseTests();

describe("waves", () => {
  test("a record of the wave no task event names (its runner died after the launch) is adopted, not launched again", async () => {
    const repo = makeRepo();
    git(repo, "branch", "main-factory-w9");
    const id = waveId(2, 2);
    await createWave({ id, repo, tag: "factory/w9", plan: null, title: "feat: w", request: "r", branch: "main-factory-w9", target: "main", base: git(repo, "rev-parse", "main"), origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    await appendWaveEvent(id, { kind: "tasks", tasks: [{ ...spec("a"), id: taskId(1) }] });
    const orphan = { ...fakeRecord(taskId(1), repo), title: "feat: Task a", tag: "factory/w9", wave: id };
    await writeTask(orphan);
    // Another wave's record is no orphan of this task.
    await writeTask({ ...fakeRecord(taskId(2), repo), title: "feat: Task a", wave: waveId(2, 3) });
    const startRunner = stubTaskRunners();
    expect(await startWaveTasks(id)).toEqual(["a"]);
    expect(taskOf(await getWave(id), "a")).toMatchObject({ taskId: taskId(1), sessionId: orphan.sessionId });
    expect((await listTasks()).map((record) => record.id)).toEqual([taskId(1), taskId(2)]);
    expect(startRunner).not.toHaveBeenCalled();
    startRunner.mockRestore();
  });

  test("a message queued on a pending task by an older release is in the pool once after the start, also when a first start failed", async () => {
    const repo = makeRepo();
    git(repo, "branch", "main-factory-w9");
    const id = waveId(2, 8);
    await createWave({ id, repo, tag: "factory/w9", plan: null, title: "feat: w", request: "r", branch: "main-factory-w9", target: "main", base: git(repo, "rev-parse", "main"), origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    await appendWaveEvent(id, { kind: "tasks", tasks: [taskEntry("a")] });
    await appendWaveEvent(id, { kind: "update", key: "a", message: "From the supervisor:\nmind the cache" });
    await appendWaveEvent(id, { kind: "update", key: "a", message: "From your orchestrator:\nand the log" });
    const startRunner = stubTaskRunners();
    startRunner.mockImplementationOnce(async (runner) => {
      await unlockFile(runner.lock);
      throw new Error("no runner");
    });
    await expect(startWaveTasks(id)).rejects.toThrow("no runner");
    expect(await startWaveTasks(id)).toEqual(["a"]);
    startRunner.mockRestore();

    const waiting = (await pendingMessages(postAddress({ role: "coder", wave: id, key: "a" }))).map(({ message }) => [message.text, messageData(message).author]);
    expect(waiting).toEqual([["mind the cache", "supervisor"], ["and the log", undefined]]);
    expect((await readWave(id)).fold.tasks[0].messages).toEqual([]);
  });

  test("the startable tasks launch together: every runner started before any launch ended", async () => {
    // The tasks poke their wave once they rest.
    installStandInRunners(["wave"]);
    agents.isolated();
    const repo = makeRepo();
    // Each new pi-slot's hook holds its runner, before the task has a state, until the gate opens.
    const [held, gate] = [join(caseDir, "held"), join(caseDir, "gate")];
    mkdirSync(held);
    const hold = `touch ${held}/$$; until [ -e ${gate} ]; do sleep 0.05; done`;
    writeFileSync(join(repo, "factory.yaml"), Bun.YAML.stringify({ hooks: { after_create: [["sh", "-c", hold]] }, gates: [] }));
    git(repo, "commit", "--quiet", "-am", "a held hook");
    git(repo, "branch", "main-factory-w9");
    const id = waveId(2, 6);
    await createWave({ id, repo, tag: "factory/w9", plan: null, title: "feat: w", request: "r", branch: "main-factory-w9", target: "main", base: git(repo, "rev-parse", "main"), origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    await appendWaveEvent(id, { kind: "tasks", tasks: [taskEntry("a"), taskEntry("b")] });
    const starting = startWaveTasks(id);
    await until(() => readdirSync(held).length === 2);
    expect((await readWave(id)).fold.tasks.map((task) => task.started)).toEqual([false, false]);
    writeFileSync(gate, "");
    expect(await starting).toEqual(["a", "b"]);
    expect((await readWave(id)).fold.tasks.every((task) => task.started)).toBe(true);
  });

  test("a stopping runner starts no further task: the launch in progress is undone, nothing of it is left", async () => {
    const repo = makeRepo();
    writeFileSync(join(repo, "factory.yaml"), 'hooks:\n  after_create:\n    - ["sleep", "2"]\ngates: []\n');
    git(repo, "commit", "--quiet", "-am", "a slow hook");
    git(repo, "branch", "main-factory-w9");
    const id = waveId(2, 4);
    await createWave({ id, repo, tag: "factory/w9", plan: null, title: "feat: w", request: "r", branch: "main-factory-w9", target: "main", base: git(repo, "rev-parse", "main"), origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    const tasks = [taskEntry("a"), taskEntry("b")];
    await appendWaveEvent(id, { kind: "tasks", tasks });
    const stopped = new AbortController();
    stopped.abort();
    expect(await startWaveTasks(id, undefined, stopped.signal)).toEqual([]);
    // Stopped while the launch's runner waits for its pi-slot (the pool runs the slow hook): its branch and record are removed.
    const stopping = new AbortController();
    // Any firing time stops the launch: the abort fires long before the 2 s hook could end, before it or while it runs.
    setTimeout(() => stopping.abort(), 500);
    expect(await startWaveTasks(id, undefined, stopping.signal)).toEqual([]);
    expect(await listTasks()).toEqual([]);
    expect(git(repo, "branch", "--format=%(refname:short)")).toBe("main\nmain-factory-w9");
    expect((await readWave(id)).fold.tasks.map((task) => task.started)).toEqual([false, false]);
    // No runner got as far as launching a coder, which would leave an agent record.
    for (const task of tasks) expect(await readAgentRecords({ kind: "task", id: task.id })).toEqual([]);
  });

  test("a task whose passed predecessors conflict stays pending: repeated starts record no launch, and tasks.cancel works", async () => {
    const repo = makeRepo();
    const base = git(repo, "rev-parse", "main");
    git(repo, "branch", "main-factory-w9");
    const id = waveId(2, 7);
    await createWave({ id, repo, tag: "factory/w9", plan: null, title: "feat: w", request: "r", branch: "main-factory-w9", target: "main", base, origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    const predecessors = [
      { key: "a", taskId: taskId(1) },
      { key: "b", taskId: taskId(2) },
    ];
    await appendWaveEvent(id, { kind: "tasks", tasks: [...predecessors.map(({ key, taskId }) => ({ ...spec(key), id: taskId })), taskEntry("c", ["a", "b"])] });
    for (const { key, taskId } of predecessors) {
      const record = await writeRestingTask(repo, "reviewing", { id: taskId, wave: id });
      await appendWaveEvent(id, { kind: "task", key, taskId, sessionId: record.sessionId });
      // Each predecessor changes the same line of a.txt its own way.
      git(repo, "switch", "--quiet", record.branch);
      writeFileSync(join(repo, "a.txt"), `${key} changed it\n`);
      git(repo, "commit", "--quiet", "-am", `feat: ${key}`);
      await appendWaveEvent(id, { kind: "task_pass", key, taskId, round: 1, tree: git(repo, "rev-parse", "HEAD^{tree}"), base });
    }
    git(repo, "switch", "--quiet", "main");
    // The runner's lock, as `startWaveTasks` is called: the cancel's poke starts no runner.
    await lockWave(id);
    try {
      const { events } = await readWave(id);
      for (let look = 0; look < 3; look++) expect(await startWaveTasks(id)).toEqual([]);
      expect((await readWave(id)).events).toEqual(events);
      await callAction("tasks.cancel", { wave: id, key: "c" });
      expect(taskOf(await getWave(id), "c").state).toBe("cancelled");
    } finally {
      await unlockFile(waveLockPath(id));
    }
  });
});
