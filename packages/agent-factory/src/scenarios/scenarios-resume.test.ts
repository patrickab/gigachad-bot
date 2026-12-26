/** A resting task resumes, in any free pi-slot and also when an older release left it (`scenario-kit.ts`): real git, runners and `pi`; the model scripted. */
import { expect } from "bun:test";
import { readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { worktreePath } from "../base/git.ts";
import { lastSlotDir, sessionFolder } from "../base/session-move.ts";
import { askSupervisor, scenario, write, type Case, type Script } from "./scenario-kit.ts";
import { toolServerPaths } from "../agents/tool-server.ts";
import { setMachine, stopAllRunners, stopToolServer } from "../task/core-test-kit.ts";
import { listTasks } from "../task/tasks.ts";

/** Task A writes a file and asks; its answer writes another and asks again; task B's model call waits on `releaseB`. */
function scriptWithHeldB(): { script: Script; afterTool: Script; releaseB: () => void } {
  let releaseB = () => {};
  // The question goes after the write's result: a question ends the coder's turn.
  let question: string | null = null;
  const afterTool: Script = () => {
    const reply = question === null ? undefined : [askSupervisor(question)];
    question = null;
    return reply;
  };
  const heldB = new Promise<void>((resolve) => (releaseB = resolve));
  const script: Script = async ({ prompt }) => {
    if (prompt.includes("TASK-B")) {
      await heldB;
      return "done";
    }
    if (prompt.includes("ANSWER-A")) {
      question = "second?";
      return [write("a2.txt", "a2\n")];
    }
    if (prompt.includes("TASK-A")) {
      question = "first?";
      return [write("a1.txt", "a1\n")];
    }
    return undefined;
  };
  return { script, afterTool, releaseB: () => releaseB() };
}

async function sessionOf(taskId: string): Promise<{ dir: string; id: string; file: string }> {
  const record = (await listTasks()).find((task) => task.id === taskId)!;
  const name = readdirSync(record.sessionDir).find((file) => file.endsWith(`_${record.sessionId}.jsonl`))!;
  return { dir: record.sessionDir, id: record.sessionId, file: join(record.sessionDir, name) };
}

const headerCwd = (text: string): string => JSON.parse(text.split("\n", 1)[0]).cwd;

async function startRestingA(c: Case): Promise<{ id: string; session: { dir: string; id: string; file: string }; before: string }> {
  const task = await c.act("tasks.start", { title: "feat: add a files", request: "TASK-A" });
  await c.wait({ ids: [task.id] });
  expect((await c.act("tasks.get", { id: task.id })).state).toBe("waiting_answer");
  const session = await sessionOf(task.id);
  const before = readFileSync(session.file, "utf8");
  expect(headerCwd(before)).toBe(sessionFolder(session));
  expect(await lastSlotDir(session)).toBe(worktreePath(c.repo, "slot-1"));
  return { id: task.id, session, before };
}

async function answerA(c: Case, id: string): Promise<void> {
  await c.act("tasks.message", { id, text: "ANSWER-A" });
  await c.wait({ ids: [id] });
  expect((await c.act("tasks.get", { id })).question).toBe("second?");
}

function expectBranchHoldsWork(c: Case, branch: string): void {
  expect(c.git("show", `${branch}:a1.txt`)).toBe("a1");
  expect(c.git("show", `${branch}:a2.txt`)).toBe("a2");
}

const held = scriptWithHeldB();
scenario("R1 a resting task resumes in another pi-slot while its last one is held: its folder points there, its file is not rewritten", held.script, async (c) => {
  setMachine({ agentSlots: 2 }, c.dir);
  const a = await startRestingA(c);
  const b = await c.act("tasks.start", { title: "feat: hold slot", request: "TASK-B" });
  await c.until(() => c.calls.some((call) => call.prompt.includes("TASK-B")));
  await answerA(c, a.id);
  expect((await c.act("tasks.get", { id: b.id })).state).toBe("running");
  const after = readFileSync(a.session.file, "utf8");
  expect(await lastSlotDir(a.session)).toBe(worktreePath(c.repo, "slot-2"));
  expect(after.startsWith(a.before)).toBe(true);
  expect(after.split("\n").length).toBeGreaterThan(a.before.split("\n").length);
  const record = (await listTasks()).find((task) => task.id === a.id)!;
  expectBranchHoldsWork(c, record.branch);
  held.releaseB();
}, { afterTool: held.afterTool });

/** Leaves the task of `session` as a release without message pools did: its question stands in the log alone, and nothing holds a pool message. */
async function forgetPools(session: { file: string }): Promise<void> {
  await stopAllRunners();
  await stopToolServer();
  const { messages } = toolServerPaths();
  for (const file of [messages, `${messages}-wal`, `${messages}-shm`]) rmSync(file, { force: true });

  const entries = readFileSync(session.file, "utf8").trimEnd().split("\n").map((line) => JSON.parse(line));
  const question = entries.find((entry) => entry.customType === "factory-question");
  expect(question.data.message).toBeString();
  delete question.data.message;
  writeFileSync(session.file, entries.map((entry) => `${JSON.stringify(entry)}\n`).join(""));
}

scenario(
  "R2 a task waiting on a question from before the message pools is answered and goes on in its round",
  ({ prompt }) => (prompt.includes("ANSWER-OLD") ? [write("b.txt", "b\n")] : [askSupervisor("which file?")]),
  async (c) => {
    const { id } = await c.act("tasks.start", { title: "feat: add b", request: "add a file" });
    await c.wait({ ids: [id] });
    await forgetPools(await sessionOf(id));
    const asking = await c.act("tasks.get", { id });
    expect([asking.state, asking.question]).toEqual(["waiting_answer", "which file?"]);

    await c.act("tasks.message", { id, text: "ANSWER-OLD" });
    await c.wait({ ids: [id] });
    const done = await c.act("tasks.get", { id });
    expect([done.state, done.round]).toEqual(["done", 1]);
    expect(c.git("show", "main:b.txt")).toBe("b");
    expect(c.calls.filter(({ prompt }) => prompt.includes("ANSWER-OLD"))).toHaveLength(1);
  },
);
