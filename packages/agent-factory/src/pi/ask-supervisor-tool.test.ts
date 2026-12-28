/**
 * A coder in a Pi of its own and its message pool: `index.ts` against a fake `pi`/`ctx` that keeps what Pi would store,
 * on a throwaway repo, the pools with the factory's own kinds in this process.
 */
import { afterEach, expect, setSystemTime, spyOn, test } from "bun:test";
import { readFileSync } from "node:fs";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { openQuestions, pendingMessages, postMessage, say } from "../agents/message-client.ts";
import { git, until } from "../base/base-test-kit.ts";
import * as lock from "../base/lock.ts";
import { callAction } from "../core.ts";
import { caseDir, fakeRecord, makeRepo, runnerHolding, TASK_ENTRY, useCoreFixture, writeRestingTask } from "../task/core-test-kit.ts";
import { liveRunners } from "../task/launch.ts";
import { lockTaskInPi, signalTaskChanged, taskLockPath, writeTask, type TaskRecord } from "../task/tasks.ts";
import { NEWS_POLL_MS } from "../task/thread-task.ts";
import { coderSeat, type CoderSeat } from "../wave/coder-seat.ts";
import { useInProcessPools } from "../wave/in-process-agents-test-kit.ts";
import { useKeptCliSpecs } from "./cli-test-kit.ts";
import factory from "./index.ts";

useInProcessPools();
useCoreFixture();
useKeptCliSpecs();

const endings: (() => unknown)[] = [];
afterEach(async () => {
  for (const end of endings.splice(0)) await end();
});

type Entry = { type: string; customType?: string; data?: any; content?: string; message?: unknown };
type ToolResult = { isError?: boolean; content: { text: string }[]; terminate?: boolean };
type Boundary = { entries: Entry[]; continue?: boolean } | undefined;

/** A Pi session on the worktree of a task that rests `blocked` after its first round; `isRecorded`: the factory knows the task. */
async function coderInPi(isRecorded = true) {
  const repo = makeRepo();
  const record = fakeRecord(crypto.randomUUID(), repo);
  const worktree = `${caseDir}/worktree`;
  git(repo, "worktree", "add", "--quiet", "-b", record.branch, worktree);
  if (isRecorded) await writeTask(record);

  const entries: Entry[] = [
    { ...TASK_ENTRY, data: { ...TASK_ENTRY.data, branch: record.branch, mainBranch: "main", baseSha: git(repo, "rev-parse", "main") } },
    { type: "custom", customType: "factory-round", data: { round: 1, trigger: "start" } },
    { type: "custom", customType: "factory-state", data: { state: "blocked", round: 1, reason: "max_rounds: gates" } },
  ];
  const handlers = new Map<string, (event: unknown, ctx: unknown) => unknown>();
  const tools = new Map<string, { execute: (...args: unknown[]) => Promise<ToolResult> }>();
  const runs: string[] = [];
  const pi = {
    registerCommand: () => undefined,
    registerMessageRenderer: () => undefined,
    registerEntryRenderer: () => undefined,
    registerShortcut: () => undefined,
    registerTool: (tool: { name: string; execute: (...args: unknown[]) => Promise<ToolResult> }) => tools.set(tool.name, tool),
    on: (name: string, handler: (event: unknown, ctx: unknown) => unknown) => handlers.set(name, handler),
    appendEntry: (customType: string, data: unknown) => entries.push({ type: "custom", customType, data }),
    sendMessage: ({ customType, content }: { customType: string; content: string }) => {
      entries.push({ type: "custom_message", customType, content });
      runs.push(content);
    },
  };
  const ctx = {
    cwd: worktree,
    isIdle: () => true,
    hasPendingMessages: () => false,
    ui: { setStatus: () => undefined, notify: () => undefined },
    sessionManager: { getSessionId: () => record.sessionId, getSessionFile: () => `${caseDir}/session.jsonl`, getBranch: () => entries, getEntries: () => entries },
  };
  factory(pi as unknown as ExtensionAPI);
  const emit = (name: string, event: unknown = {}) => handlers.get(name)?.(event, ctx);
  const boundary = async (name: string, event: object) => {
    const result = (await emit(name, { outcome: "completed", entries: [], ...event })) as Boundary;
    entries.push(...(result?.entries ?? []));
    return result;
  };
  endings.push(() => emit("session_shutdown"));
  await emit("session_start");
  return {
    record,
    /** The texts of the runs the extension started itself. */
    runs,
    states: () => entries.filter(({ customType }) => customType === "factory-state").map(({ data }) => `${data.state} ${data.round}`),
    of: (customType: string) => entries.filter((entry) => entry.customType === customType).map(({ data }) => data),
    /** A typed message as Pi takes it; answers what the `input` handler made of it. */
    type: async (text: string, isRefusedByPi = false) => {
      const input = (await emit("input", { text, source: "interactive" })) as { action: string; text?: string } | undefined;
      if (input?.action === "handled") return input;
      if (isRefusedByPi) return input;
      entries.push({ type: "message", message: { role: "user", content: input?.text ?? text } });
      await emit("before_agent_start", { messageType: "user", systemPromptOptions: { sections: {} } });
      return input;
    },
    handOver: () => tools.get("coder_done")!.execute("call", { done: "done", open_points: [] }, undefined, undefined, ctx),
    message: (params: object) => tools.get("factory_message")!.execute("call", params, undefined, undefined, ctx),
    callTool: () => emit("tool_call", { toolName: "read", input: { path: "a.txt" } }) as Promise<{ block: boolean; terminate: boolean } | undefined>,
    stepEnd: () => boundary("turn_end", { toolResults: [{}] }),
    runEnd: async () => {
      const result = await boundary("agent_before_settle", {});
      if (result?.continue !== true) await emit("agent_settled", { aborted: false });
      return result;
    },
  };
}

const seatOf = async (record: TaskRecord): Promise<CoderSeat> => (await coderSeat(record))!;
const ASK = { action: "ask", to: "supervisor", message: "Which table?" };

/** The supervisor's answer to the coder's newest question, without a signal. */
async function answer(record: TaskRecord, text: string): Promise<void> {
  const { pool, partner, post } = await seatOf(record);
  await say({ pool, from: partner, to: post, text, author: "supervisor" });
}

test("an ask without a default pauses the task and its answer resumes the same round", async () => {
  const pi = await coderInPi();
  await pi.type("go on");
  expect(await pi.message(ASK)).toMatchObject({ terminate: true });
  expect(await pi.stepEnd()).toBeUndefined();
  await pi.runEnd();
  const { partner } = await seatOf(pi.record);
  const [question] = await openQuestions(partner);
  expect(pi.of("factory-question")).toEqual([{ text: "Which table?", message: question!.id }]);
  expect(pi.states()).toEqual(["blocked 1", "running 2", "waiting_answer 2"]);

  await answer(pi.record, "ACCOUNTS");
  signalTaskChanged(pi.record.id);
  await until(() => pi.runs.length > 0);
  expect(pi.runs).toEqual([expect.stringContaining("ACCOUNTS")]);
  expect(pi.states().at(-1)).toBe("running 2");
  expect(pi.of("factory-message")).toHaveLength(1);
});

test("a question answered before the run ended pauses nothing: the round goes on with the answer", async () => {
  const pi = await coderInPi();
  await pi.type("go on");
  await pi.message(ASK);
  await answer(pi.record, "BEFORE-STEP-END");
  expect(await pi.stepEnd()).toMatchObject({ continue: true, entries: [{ content: expect.stringContaining("BEFORE-STEP-END") }] });

  await pi.message(ASK);
  await pi.stepEnd();
  await answer(pi.record, "BEFORE-RUN-END");
  expect(await pi.runEnd()).toMatchObject({ continue: true, entries: [{ content: expect.stringContaining("BEFORE-RUN-END") }] });
  expect(pi.of("factory-question")).toEqual([]);
  expect(pi.states()).toEqual(["blocked 1", "running 2"]);
});

test("after an ask beside other tool calls the next step's calls are refused, only while the question is open", async () => {
  const pi = await coderInPi();
  await pi.type("go on");
  await pi.message(ASK);
  expect(await pi.callTool()).toBeUndefined();
  await pi.stepEnd();
  expect(await pi.callTool()).toMatchObject({ block: true, terminate: true });
  await answer(pi.record, "ACCOUNTS");
  expect(await pi.callTool()).toBeUndefined();
  expect(await pi.stepEnd()).toMatchObject({ continue: true });
});

test("a question with a default pauses nothing, and a message reaches the running coder at its step's end", async () => {
  const pi = await coderInPi();
  await pi.type("go on");
  expect((await pi.message({ ...ASK, default: "users" })).terminate).toBeUndefined();
  const { pool, partner, post } = await seatOf(pi.record);
  await postMessage({ kind: "message", pool, from: partner, to: post, text: "USE-TABS" });
  expect(await pi.stepEnd()).toMatchObject({ continue: true, entries: [{ content: expect.stringContaining("USE-TABS") }] });
  expect(pi.states().at(-1)).toBe("running 2");
});

test("an answer typed into the paused session closes the question and reaches the coder once", async () => {
  const pi = await coderInPi();
  await pi.type("go on");
  await pi.message(ASK);
  await pi.stepEnd();
  await pi.runEnd();
  expect(await pi.type("ACCOUNTS")).toMatchObject({ action: "transform", text: expect.stringContaining("ACCOUNTS") });
  const { partner, post } = await seatOf(pi.record);
  expect(await openQuestions(partner)).toEqual([]);
  expect(pi.states().at(-1)).toBe("running 2");

  signalTaskChanged(pi.record.id);
  await until(async () => (await pendingMessages(post)).length === 0 || (await pi.stepEnd(), false));
  expect([pi.of("factory-message").length, pi.runs]).toEqual([1, []]);
});

test("a task the factory has no record of asks the user of its session, whose next message answers it", async () => {
  const pi = await coderInPi(false);
  await pi.type("go on");
  expect(await pi.message(ASK)).toMatchObject({ terminate: true });
  await pi.stepEnd();
  await pi.runEnd();
  expect(pi.of("factory-question")).toEqual([{ text: "Which table?" }]);
  expect(await pi.type("ACCOUNTS")).toBeUndefined();
  expect(pi.states()).toEqual(["blocked 1", "running 2", "waiting_answer 2", "running 2"]);
});

test("a message to a task a Pi works starts no runner and returns at once; the Pi's run ends without the lock", async () => {
  const record = await writeRestingTask(makeRepo());
  const startRunner = spyOn(lock, "startRunner");
  endings.push(() => startRunner.mockRestore());
  await lockTaskInPi(record.id);
  const startedAt = Date.now();
  await callAction("tasks.message", { id: record.id, text: "go on" });
  expect(Date.now() - startedAt).toBeLessThan(5_000);
  expect(startRunner).not.toHaveBeenCalled();
  expect(await pendingMessages((await seatOf(record)).post)).toHaveLength(1);
  await lock.unlockFile(taskLockPath(record.id));

  const pi = await coderInPi();
  await pi.type("go on");
  expect(await lock.lockHeld(taskLockPath(pi.record.id))).toBe(true);
  await pi.handOver();
  await pi.runEnd();
  await until(async () => !(await lock.lockHeld(taskLockPath(pi.record.id))));
});

test("a typed message Pi refuses for want of a model leaves the task to others, an answered one blocked", async () => {
  const pi = await coderInPi();
  const isHeld = () => lock.lockHeld(taskLockPath(pi.record.id));
  endings.push(() => setSystemTime());
  await pi.type("go on", true);
  expect(await isHeld()).toBe(true);
  // The Pi's look must see the run missing before the limit passes.
  await Bun.sleep(2 * NEWS_POLL_MS);
  setSystemTime(Date.now() + 60_000);
  await until(async () => !(await isHeld()));
  expect(pi.states()).toEqual(["blocked 1"]);

  await pi.type("go on");
  await pi.message(ASK);
  await pi.stepEnd();
  await pi.runEnd();
  await pi.type("ACCOUNTS", true);
  await Bun.sleep(2 * NEWS_POLL_MS);
  setSystemTime(Date.now() + 60_000);
  await until(async () => !(await isHeld()));
  expect(pi.states().at(-1)).toBe("blocked 2");
});

test("a Pi that holds the task's lock is no live runner although its arguments name the session; a runner after a crashed one is", async () => {
  const ownArgument = readFileSync("/proc/self/cmdline", "utf8").split("\0")[1]!;
  const record = await writeRestingTask(makeRepo(), "blocked", { sessionId: ownArgument });
  await lockTaskInPi(record.id);
  expect(await lock.lockRunner(taskLockPath(record.id), record.sessionId)).toBe(process.pid);
  expect(await liveRunners(record)).toEqual([]);

  // The mark of the Pi stays, as after a crash.
  await lock.unlockFile(taskLockPath(record.id));
  const runner = await runnerHolding(taskLockPath(record.id), record.sessionId, { ...process.env, FAKE_RUNNER_END: `${caseDir}/runner-end` });
  endings.push(() => runner.kill());
  await until(async () => (await liveRunners(record)).includes(runner.pid));
});
