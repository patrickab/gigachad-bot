/**
 * The retired `factory_ask_supervisor` and `factory_note` (`agent-tools.ts`) of a coder thread that has them, run as the
 * tool server runs them: `agent-call.ts` in a child process, its caller from a thread record naming the task. What they leave is read from
 * the task's tool outbox, as the task runner drains it. The refusals of `factory_note` run the table's tool in this
 * process (`callInProcess`): the refused ask goes through the child.
 */
import { afterAll, expect, test } from "bun:test";
import { randomUUID } from "node:crypto";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { State } from "../answers.ts";
import { pendingMessages } from "../agents/message-client.ts";
import { postAddress } from "../agents/messages.ts";
import { threadRecordPath, type ThreadRecord } from "../agents/tool-server.ts";
import { writeTask, type TaskRecord } from "../task/tasks.ts";
import { drainOutbox, type OutboxLine } from "../task/tool-outbox.ts";
import { AGENT_TOOLS, type AgentToolResult } from "../actions/agent-tools.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { ASSIGNMENT_ENV } from "../base/thread-record.ts";
import { useInProcessPools } from "../wave/in-process-agents-test-kit.ts";
import { appendWaveEvent, createWave } from "../wave/wave-store.ts";

useInProcessPools();

const AGENT_CALL = join(import.meta.dirname, "..", "agent-call.ts");
const scratch = await mkdtemp(join(tmpdir(), "coder-thread-tools-test-"));
afterAll(() => rm(scratch, { recursive: true, force: true }));

/** A coder thread on a task whose log ends in `state`; answers its engine session id and its task. */
async function coderThread(state: State): Promise<{ session: string; task: TaskRecord }> {
  const root = await mkdtemp(join(scratch, "task-"));
  const id = randomUUID();
  const sessionId = randomUUID();
  const task: TaskRecord = { id, repo: root, branch: "task", title: "feat: a", sessionId, sessionDir: join(root, "sessions"), createdAt: new Date().toISOString(), tag: "test", plan: null, wave: null, origin: null, start: "" };
  await writeTask(task);
  const log = [
    { type: "custom", customType: "factory-task", data: { request: "Build it. [p1] keep it short" } },
    { type: "custom", customType: "factory-state", data: { state, round: 1, reason: "" } },
  ];
  await mkdir(task.sessionDir, { recursive: true });
  await writeFile(join(task.sessionDir, `2026_${sessionId}.jsonl`), log.map((entry) => JSON.stringify(entry)).join("\n") + "\n");
  const session = `thread-${randomUUID()}`;
  const record: ThreadRecord = { role: "coder", systemPrompt: "", startedAt: 0, workspace: root, values: { [AGENT_VALUE.taskSession]: "1", [AGENT_VALUE.agentRole]: "coder", [AGENT_VALUE.taskId]: id } };
  await mkdir(join(threadRecordPath(session), ".."), { recursive: true });
  await writeFile(threadRecordPath(session), JSON.stringify(record));
  return { session, task };
}

async function agentCall(tool: string, session: string, params: Record<string, unknown>): Promise<{ text: string; isError: boolean }> {
  // `env` given: Bun's default is the environment the test process started with, not the preload's agent dir.
  const child = Bun.spawn(["bun", AGENT_CALL, tool, "--session", session], { env: process.env, stdin: new Blob([JSON.stringify(params)]), stdout: "pipe", stderr: "inherit" });
  const output = await new Response(child.stdout).text();
  await child.exited;
  return JSON.parse(output) as { text: string; isError: boolean };
}

/** The tool as the child runs it: the thread record is the assignment. */
async function callInProcess(name: string, session: string, task: TaskRecord, params: Record<string, unknown>): Promise<AgentToolResult> {
  const savedAssignment = process.env[ASSIGNMENT_ENV];
  process.env[ASSIGNMENT_ENV] = threadRecordPath(session);
  try {
    const tool = AGENT_TOOLS.find((candidate) => candidate.name === name)!;
    return await tool.execute(params, { cwd: task.repo, sessionId: session, signal: new AbortController().signal });
  } finally {
    if (savedAssignment === undefined) delete process.env[ASSIGNMENT_ENV];
    else process.env[ASSIGNMENT_ENV] = savedAssignment;
  }
}

const outbox = (task: TaskRecord): Promise<OutboxLine[]> => drainOutbox({ dir: task.sessionDir, id: task.sessionId });

test("an ask on a running task appends exactly one ask line", async () => {
  const { session, task } = await coderThread("running");
  const answer = await agentCall("factory_ask_supervisor", session, { question: "Which way?" });
  expect(answer.isError).toBe(false);
  expect(await outbox(task)).toEqual([{ kind: "ask", question: "Which way?", ask: null }]);
});

test("an ask on a resting task is refused and appends nothing", async () => {
  const { session, task } = await coderThread("blocked");
  const answer = await agentCall("factory_ask_supervisor", session, { question: "Which way?" });
  expect(answer.isError).toBe(true);
  expect(await outbox(task)).toEqual([]);
});

// The fixture's request lists only [p1] and its task is in no wave.
const NOTE_REFUSALS: [string, Record<string, string>, string][] = [
  ["empty text", { kind: "risk", text: "  " }, "text must not be empty"],
  ["point on a note that is not left", { kind: "risk", text: "r", point: "p1" }, "point names a listed point of a left note only: leave it out"],
  ["task on a note that is not a handover", { kind: "risk", text: "r", task: "b" }, "task names the receiver of a handover only: leave it out"],
  ["a left note without point", { kind: "left", text: "why" }, "a left note needs point: the id of the listed point you leave"],
  ["a left note with an unlisted point", { kind: "left", text: "why", point: "p2" }, "your request lists no point [p2]"],
  ["a handover without task", { kind: "handover", text: "h" }, "a handover needs task: the key of the wave's task it goes to"],
  ["a handover for a task in no wave", { kind: "handover", text: "h", task: "b" }, "this task belongs to no wave: name the point in your last message"],
];

test.each(NOTE_REFUSALS)("a note refuses %s", async (_case, params, refusal) => {
  const { session, task } = await coderThread("running");
  expect(await callInProcess("factory_note", session, task, params)).toEqual({ text: `factory_note: ${refusal}`, isError: true });
  expect(await outbox(task)).toEqual([]);
});

test("a handover reaches the wave's orchestrator in the coder's pool, naming its task, and never the outbox", async () => {
  const { session, task } = await coderThread("running");
  const wave = randomUUID();
  await createWave({ id: wave, repo: task.repo, tag: "t/handover", plan: null, title: "feat: wave", request: "r", goal: "g", branch: "wave", target: "main", base: "abc", origin: null, createdAt: task.createdAt, overrides: {} });
  await appendWaveEvent(wave, { kind: "tasks", tasks: [{ key: "from", id: task.id, title: task.title, request: "r", after: [], review: false }] });
  await writeTask({ ...task, wave });

  const answer = await callInProcess("factory_note", session, task, { kind: "handover", text: "KEEP-THE-NAME", task: "other" });
  expect(answer.isError).toBe(false);
  const waiting = await pendingMessages(postAddress({ role: "orchestrator", wave }));
  expect(waiting.map(({ message }) => message)).toEqual([expect.objectContaining({ kind: "message", from: postAddress({ role: "coder", wave, key: "from" }), text: "Handover for task other: KEEP-THE-NAME" })]);
  expect(await outbox(task)).toEqual([]);
});

test("a note appends one note line", async () => {
  const { session, task } = await coderThread("running");
  expect((await agentCall("factory_note", session, { kind: "left", text: "out of scope", point: "p1" })).isError).toBe(false);
  expect(await outbox(task)).toEqual([{ kind: "note", note: { kind: "left", text: "out of scope", point: "p1" } }]);
});
