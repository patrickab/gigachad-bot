/**
 * The steps of a wave's task (`wave-task-steps.ts`): named by key or id, the order kept when it is cancelled pending, its
 * removal once its wave merged, what a cancel of a started task records without any runner and when it ends the task's
 * scouts, and what `tasks.message` leaves in the pools and starts. Task runners are stood in for.
 */
import { afterEach, expect, mock, spyOn } from "bun:test";
import { rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { MessageId, PostAddress } from "harness-bridge/message-pools";
import { openTestPools, orchestratedWave, sentCommands, stubTaskRunners } from "../actions/actions-test-kit.ts";
import { startMessageReactions, type MessageReactions } from "../actions/thread-supervisors.ts";
import * as messageClient from "../agents/message-client.ts";
import { openQuestions, pendingMessages, postMessage } from "../agents/message-client.ts";
import { messageData, postAddress } from "../agents/messages.ts";
import { readScout, scoutDir, writeScoutDeclaration } from "../agents/scouts.ts";
import type { State } from "../answers.ts";
import * as lock from "../base/lock.ts";
import { handLockFile, unlockFile } from "../base/lock.ts";
import { callAction } from "../core.ts";
import { callFactoryTool } from "../actions/factory-tool.ts";
import { caseTests, git, until } from "../base/base-test-kit.ts";
import { caseDir, fakeRecord, makeRepo, stateEntry, stateOf, TASK_ENTRY, taskEntry, taskId, useCoreFixture, waveId, writeRestingTask, writeSession } from "../task/core-test-kit.ts";
import { isCancelRequested, lockTaskInPi, requestCancel, taskLockPath, tasksDir, writeTask, type TaskRecord } from "../task/tasks.ts";
import { deliverToCoderPost } from "./coder-delivery.ts";
import { coderSeat } from "./coder-seat.ts";
import type { WaveTaskEntry } from "./wave-record.ts";
import { completeRequestedCancels, findTask, findTaskToRead } from "./wave-task-steps.ts";
import { appendWaveEvent, createWave, readWave, removeWave } from "./wave-store.ts";
import * as waveStore from "./wave-store.ts";
import { useInProcessPools } from "./in-process-agents-test-kit.ts";
import { declaration, liveWaveRunner, makeUnreadable } from "./wave-test-kit.ts";

useInProcessPools();
useCoreFixture();
afterEach(() => mock.restore());

const test = caseTests();

/** A building wave of pending `tasks`, its runner's lock held by a stand-in so a poke starts none; `release` ends it. */
async function waveOfPendingTasks(n: number, tasks: WaveTaskEntry[]): Promise<{ repo: string; branch: string; wave: string; release: () => Promise<void> }> {
  const repo = makeRepo(true, `repo-${n}`);
  const branch = `main-plan-k${n}`;
  git(repo, "branch", branch);
  const wave = waveId(6, n);
  await createWave(declaration(wave, { repo, tag: `plan/k${n}`, plan: null, branch, base: git(repo, "rev-parse", "main"), origin: null }));
  await appendWaveEvent(wave, { kind: "tasks", tasks });
  return { repo, branch, wave, release: await liveWaveRunner(wave) };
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

test("a task to read is named by its id, the start of it or its key; a text that fits two is refused with both", async () => {
  const started = fakeRecord(taskId(5), "/repo");
  // Its id starts with the key of the pending task `beef`.
  const beefRecord = fakeRecord(`beef${taskId(6).slice(4)}`, "/repo");
  await writeTask(beefRecord);
  const [pending, beef] = [taskEntry("pending"), taskEntry("beef")];
  const { wave, release } = await waveOfPendingTasks(20, [{ ...taskEntry("started"), id: started.id }, pending, beef]);
  try {
    await writeTask({ ...started, wave });
    await appendWaveEvent(wave, { kind: "task", key: "started", taskId: started.id, sessionId: started.sessionId });

    const found: [string, string][] = [[started.id, started.id], [started.id.slice(0, 13), started.id], ["started", started.id], ["pending", pending.id], [pending.id, pending.id]];
    for (const [name, id] of found) expect([name, (await findTaskToRead(name)).id]).toEqual([name, id]);
    const bothNamed = `fits 2 tasks (${beef.id} = beef of wave ${wave.slice(0, 8)}, ${beefRecord.id})`;
    await expect(findTaskToRead("beef")).rejects.toMatchObject({ code: "invalid", message: expect.stringContaining(bothNamed) });
    await expect(findTaskToRead("unknown")).rejects.toMatchObject({ code: "not_found" });
    await expect(findTaskToRead(" ")).rejects.toMatchObject({ code: "invalid" });
  } finally {
    await release();
  }
});

test("an unreadable wave costs a task to read only a name that no readable task has, and is named then", async () => {
  const started = fakeRecord(taskId(7), "/repo");
  await writeTask(started);
  const { wave, release } = await waveOfPendingTasks(21, [taskEntry("lost")]);
  try {
    makeUnreadable(wave);

    expect((await findTaskToRead(started.id.slice(0, 13))).id).toBe(started.id);
    await expect(findTaskToRead("lost")).rejects.toMatchObject({ code: "failed", message: expect.stringContaining(`wave ${wave}`) });
  } finally {
    await release();
    // A later case's listing of every wave would throw on it.
    await removeWave(wave);
  }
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

/** No new runner of a task starts. */
const failRunnerStarts = () =>
  spyOn(lock, "startRunner").mockImplementation(async (runner) => {
    await unlockFile(runner.lock);
    throw new Error("no bun");
  });

/** A task whose runner died in the middle of its merge, right after it noted `commit` as what `main` moves to. */
async function mergingTask(repo: string, commit: string): Promise<TaskRecord> {
  const record = await writeRestingTask(repo, "merging");
  const before = git(repo, "rev-parse", "main");
  writeSession(record, [TASK_ENTRY, stateEntry("merging"), { type: "custom", customType: "factory-merge-intent", timestamp: "2026-01-01T00:00:02.000Z", data: { commit, before } }]);
  return record;
}

/** A blocked task whose worktree git still lists, though its folder is gone. */
async function taskWithMissingWorktree(repo: string): Promise<TaskRecord> {
  const record = await writeRestingTask(repo);
  const worktree = join(caseDir, "worktree");
  git(repo, "worktree", "add", "--quiet", worktree, record.branch);
  rmSync(worktree, { recursive: true });
  return record;
}

/** A blocked task without any worktree. */
async function taskWithoutWorktree(repo: string): Promise<TaskRecord> {
  const record = await taskWithMissingWorktree(repo);
  git(repo, "worktree", "prune");
  return record;
}

/** A task whose runner ended before it recorded anything. */
async function unrecordedTask(repo: string): Promise<TaskRecord> {
  const record = await writeRestingTask(repo);
  rmSync(record.sessionDir, { recursive: true });
  return record;
}

const cancelledTasks: [name: string, write: (repo: string) => Promise<TaskRecord>][] = [
  ["a blocked task whose worktree is gone", taskWithoutWorktree],
  ["a blocked task whose worktree is registered but missing", taskWithMissingWorktree],
  ["an interrupted task", (repo) => writeRestingTask(repo, "running")],
  ["a task whose runner never recorded anything", unrecordedTask],
  ["a merging task whose merge did not land", async (repo) => mergingTask(repo, git(repo, "commit-tree", "main^{tree}", "-p", "main", "-m", "not landed"))],
];
for (const [name, write] of cancelledTasks) {
  test(`${name} ends cancelled although no runner starts`, async () => {
    failRunnerStarts();
    const record = await write(makeRepo());
    expect(await callAction("tasks.cancel", { id: record.id })).toMatchObject({ state: "cancelled", interrupted: false });
    expect(isCancelRequested(record.id)).toBe(false);
  });
}

test("cancelling an interrupted merging task whose merge landed ends it done", async () => {
  const repo = makeRepo();
  const record = await mergingTask(repo, git(repo, "rev-parse", "main"));
  await callAction("tasks.cancel", { id: record.id });
  expect(await stateOf(record)).toBe("done");
});

test("a cancel throws and stays asked for while it cannot be told whether the merge landed", async () => {
  const record = await mergingTask(makeRepo(), "f".repeat(40));
  await expect(callAction("tasks.cancel", { id: record.id })).rejects.toThrow("merge-base");
  expect([await stateOf(record), isCancelRequested(record.id)]).toEqual(["merging", true]);
});

test("a retried task is not cancelled by the earlier request", async () => {
  stubTaskRunners();
  const record = await writeRestingTask(makeRepo());
  await requestCancel(record.id);
  await callAction("tasks.retry", { id: record.id });
  await completeRequestedCancels([record.id], console.error);
  expect(await stateOf(record)).toBe("blocked");
});

/** A blocked task with a queued scout, its lock held by a user's Pi; `scoutState` reads the scout's state. */
async function taskWithScoutHeldByPi(): Promise<{ record: TaskRecord; scoutState: () => Promise<string> }> {
  const repo = makeRepo();
  const record = await writeRestingTask(repo);
  const caller = { kind: "task" as const, id: record.id };
  const dir = scoutDir(caller, taskId(9));
  await writeScoutDeclaration(dir, { id: taskId(9), role: "scout", answerContract: null, caller, repo, cwd: repo, concern: "how a works", params: {}, mapStore: "app", plan: null, commit: "abc", agent: { tier: "small", model: "test/scout", thinking: null }, createdAt: "2026-01-01T00:00:00.000Z" });
  await lockTaskInPi(record.id);
  return { record, scoutState: async () => (await readScout(dir)).fold.state };
}

test("a cancel refused as busy leaves the task's scouts running", async () => {
  const { record, scoutState } = await taskWithScoutHeldByPi();
  await expect(callAction("tasks.cancel", { id: record.id })).rejects.toMatchObject({ code: "busy" });
  expect([await stateOf(record), await scoutState()]).toEqual(["blocked", "queued"]);
});

test("a remembered cancel, completed once the task is free, ends the task and its scouts", async () => {
  const { record, scoutState } = await taskWithScoutHeldByPi();
  await expect(callAction("tasks.cancel", { id: record.id })).rejects.toMatchObject({ code: "busy" });
  await unlockFile(taskLockPath(record.id));
  await completeRequestedCancels([record.id], console.error);
  expect([await stateOf(record), await scoutState()]).toEqual(["cancelled", "cancelled"]);
});

/** What waits at `post`: each text with who the factory says wrote it. */
const waitingAt = async (post: PostAddress) => (await pendingMessages(post)).map(({ message }) => [message.text, messageData(message).author]);

/** The task's coder asks its partner and the task waits for the answer, as its runner records it. */
async function askAndWait(record: TaskRecord): Promise<MessageId> {
  const { pool, post, partner } = (await coderSeat(record))!;
  const { id, text } = await postMessage({ kind: "question", pool, from: post, to: partner, text: "Which table?", default: null });
  writeSession(record, [TASK_ENTRY, { type: "custom", customType: "factory-question", timestamp: "2026-01-01T00:00:00.500Z", data: { text, message: id } }, stateEntry("waiting_answer")]);
  return id;
}

test("a message to a pending wave task waits in its coder's pool and leaves the wave's log alone", async () => {
  const { wave, release } = await waveOfPendingTask(2);
  try {
    expect(await callAction("tasks.message", { wave, key: "a", text: "mind the cache" })).toMatchObject({ key: "a", queued: true });
    expect(await waitingAt(postAddress({ role: "coder", wave, key: "a" }))).toEqual([["mind the cache", "owner"]]);
    expect((await readWave(wave)).events.map((event) => event.kind)).toEqual(["tasks"]);
  } finally {
    await release();
  }
});

test("an answer to an older question of a task that waits with a newer one goes to the older and starts no runner", async () => {
  const startRunner = stubTaskRunners();
  const record = await writeRestingTask(makeRepo());
  const { pool, post, partner } = (await coderSeat(record))!;
  const older = await postMessage({ kind: "question", pool, from: post, to: partner, text: "OLDER", default: "guess" });
  const awaited = await askAndWait(record);

  await callAction("tasks.message", { id: record.id, question: older.id, text: "to the older" }, { origin: "session-0" });

  expect((await pendingMessages(post)).map(({ message }) => message)).toMatchObject([{ kind: "answer", question: older.id, text: "to the older" }]);
  expect((await openQuestions(partner)).map(({ id }) => id)).toEqual([awaited]);
  expect(startRunner).not.toHaveBeenCalled();
});

test("a message to a task that waits answers its question and starts one runner; a second one before the runner took it is a message", async () => {
  const startRunner = stubTaskRunners();
  const record = await writeRestingTask(makeRepo());
  const question = await askAndWait(record);
  startRunner.mockImplementation(async (runner) => unlockFile(runner.lock));
  await callAction("tasks.message", { id: record.id, text: "users" }, { origin: "session-0" });
  await callAction("tasks.message", { id: record.id, text: "and roles" }, { origin: "session-0" });

  const { post, partner } = (await coderSeat(record))!;
  const [answer, second] = (await pendingMessages(post)).map(({ message }) => message);
  expect(answer).toMatchObject({ kind: "answer", question, text: "users", data: { author: "supervisor" } });
  expect(second).toMatchObject({ kind: "message", text: "and roles" });
  expect(await openQuestions(partner)).toEqual([]);
  expect(sentCommands(startRunner)[0]).toEqual([record.id, "/factory messages"]);
});

for (const state of ["blocked", "cancelled", "done"] satisfies State[]) {
  test(`a message takes a ${state} lone task up`, async () => {
    const startRunner = stubTaskRunners();
    const record = await writeRestingTask(makeRepo(), state);
    await callAction("tasks.message", { id: record.id, text: "also do b" });
    expect(sentCommands(startRunner)).toEqual([[record.id, "/factory messages"]]);
    expect(await waitingAt(postAddress({ role: "coder", task: record.id }))).toEqual([["also do b", "owner"]]);
  });
}

test("a message that started a run but has not reached the coder starts no other one and stays in the pool", async () => {
  const startRunner = stubTaskRunners();
  const record = await writeRestingTask(makeRepo());
  const { pool, post, partner } = (await coderSeat(record))!;
  const { id, text } = await postMessage({ kind: "message", pool, from: partner, to: post, text: "go on" });
  writeSession(record, [TASK_ENTRY, { type: "custom", customType: "factory-message", timestamp: "2026-01-01T00:00:00.500Z", data: { text, message: id } }, stateEntry("blocked")]);
  await deliverToCoderPost(post, { role: "coder", task: record.id });
  expect(startRunner).not.toHaveBeenCalled();
  expect(await waitingAt(post)).toEqual([["go on", undefined]]);
});

test("a message whose runner does not start fails, and is kept for the next one", async () => {
  const startRunner = spyOn(lock, "startRunner").mockImplementation(async (runner) => {
    await unlockFile(runner.lock);
    throw new Error("no bun");
  });
  const record = await writeRestingTask(makeRepo());
  await expect(callAction("tasks.message", { id: record.id, text: "go on" })).rejects.toMatchObject({ code: "failed", message: expect.stringContaining("no bun") });
  expect(startRunner).toHaveBeenCalledTimes(1);
  expect(await waitingAt(postAddress({ role: "coder", task: record.id }))).toEqual([["go on", "owner"]]);
});

for (const isStartFailing of [true, false]) {
  const outcome = isStartFailing ? "learns that no runner starts" : "sees the runner it started";
  test(`whoever sends a message the tool server sees first ${outcome}`, async () => {
    const record = await writeRestingTask(makeRepo());
    const startRunner = spyOn(lock, "startRunner").mockImplementation(async (runner) => {
      // Long enough for the sender to meet the held lock.
      await Bun.sleep(200);
      if (!isStartFailing) return void (await handLockFile(runner.lock, holder.pid));
      await unlockFile(runner.lock);
      throw new Error("no bun");
    });
    // The runner's stand-in ends with its input, so also when this process dies.
    const holder = Bun.spawn(["sh", "-c", "read _", "sh", record.sessionId], { stdin: "pipe" });
    const errors: unknown[] = [];
    let reactions: MessageReactions | undefined;
    const closePools = await openTestPools((message) => reactions?.arrived(message));
    reactions = startMessageReactions({ onError: (error) => errors.push(error), graceMs: 60_000 });
    const { say } = messageClient;
    spyOn(messageClient, "say").mockImplementation(async (message) => {
      const said = await say(message);
      await until(() => startRunner.mock.calls.length === 1);
      return said;
    });
    try {
      const sent = callAction("tasks.message", { id: record.id, text: "go on" });
      if (isStartFailing) await expect(sent).rejects.toMatchObject({ code: "failed", message: expect.stringContaining("no bun") });
      else expect(await sent).toMatchObject({ running: true });
      expect([startRunner.mock.calls.length, errors.length]).toEqual(isStartFailing ? [2, 1] : [1, 0]);
    } finally {
      await reactions.stop();
      await closePools();
      holder.kill();
      await holder.exited;
    }
  });
}

test("a refused message is stored nowhere: the task merges, is done in its wave, or its wave has left building", async () => {
  const startRunner = stubTaskRunners();
  const cases: { state: State; stage: "building" | "reviewing" }[] = [
    { state: "merging", stage: "building" },
    { state: "done", stage: "building" },
    { state: "blocked", stage: "reviewing" },
  ];
  for (const [index, { state, stage }] of cases.entries()) {
    const task = taskEntry("a");
    const { repo, wave, release } = await waveOfPendingTasks(20 + index, [task]);
    try {
      const { sessionId } = await writeRestingTask(repo, state, { id: task.id, wave });
      await appendWaveEvent(wave, { kind: "task", key: "a", taskId: task.id, sessionId });
      await appendWaveEvent(wave, { kind: "stage", stage, reason: null });
      await expect(callAction("tasks.message", { wave, key: "a", text: "more" })).rejects.toMatchObject({ code: "refused" });
      expect(await waitingAt(postAddress({ role: "coder", wave, key: "a" }))).toEqual([]);
    } finally {
      await release();
    }
  }
  expect(startRunner).not.toHaveBeenCalled();
});

test("the orchestrator's inbox holds what the owner and the supervisor said to its coders, not what it said itself", async () => {
  stubTaskRunners();
  const pokeWave = spyOn(waveStore, "pokeWave").mockResolvedValue(true);
  const repo = makeRepo();
  const { wave } = await orchestratedWave(repo, "session-0");
  const [started, pending] = [taskEntry("a"), taskEntry("b")];
  await appendWaveEvent(wave, { kind: "tasks", tasks: [started, pending] });
  await appendWaveEvent(wave, { kind: "stage", stage: "building", reason: null });
  const { sessionId } = await writeRestingTask(repo, "blocked", { id: started.id, wave });
  await appendWaveEvent(wave, { kind: "task", key: "a", taskId: started.id, sessionId });

  await callAction("tasks.message", { wave, key: "a", text: "OWNERS" });
  await callAction("tasks.message", { wave, key: "b", text: "SUPERVISORS" }, { origin: "session-0" });
  for (const key of ["a", "b"]) await callFactoryTool({ action: "tasks.message", key, text: "ITS-OWN" }, "orchestrator", { wave });
  pokeWave.mockRestore();

  expect(await waitingAt(postAddress({ role: "coder", wave, key: "a" }))).toEqual([["OWNERS", "owner"], ["ITS-OWN", undefined]]);
  expect(await waitingAt(postAddress({ role: "coder", wave, key: "b" }))).toEqual([["SUPERVISORS", "supervisor"], ["ITS-OWN", undefined]]);
  expect(await waitingAt(postAddress({ role: "orchestrator", wave }))).toEqual([
    [expect.stringMatching(/owner.* task a[^]*OWNERS/), undefined],
    [expect.stringMatching(/supervisor.* task b[^]*SUPERVISORS/), undefined],
  ]);
});
