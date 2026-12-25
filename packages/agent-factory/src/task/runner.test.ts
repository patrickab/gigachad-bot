/**
 * The task's runner (`runner.ts`) with the kit's fake `pi` in a real pi-slot host. Most tests run its command in this
 * process (`runHere`); what only a process of its own shows (a real signal, its exit code, the detached start) starts one.
 */
import { describe, expect, spyOn, test } from "bun:test";
import { appendFileSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { caseDir, fakeRecord, git, ID_1, ID_2, makeRepo, noted, stateOf, TASK_AGENTS, until, useCoreFixture } from "./core-test-kit.ts";
import { sessionFile } from "../agents/agent-runs.ts";
import { readAgentContexts } from "../agents/agent-contexts.ts";
import { sendCommand } from "./launch.ts";
import { acquireSlot, lookPiSlots } from "../pool/pi-slots.ts";
import { saveDeadTaskWork } from "./prepare-branch.ts";
import { runTaskCommand, taskLaunch } from "./runner.ts";
import * as sessionInbox from "./session-inbox.ts";
import { CHECK_INTERVAL_MS } from "./thread-task.ts";
import { lockTask, signalTaskChanged, taskLockPath, taskLogPath, writeTask, type TaskRecord } from "./tasks.ts";

useCoreFixture();

const RUNNER = join(import.meta.dir, "runner.ts");

/** The task of this test: its branch off `main` of the case's repo, its record written, its inbox under the case dir. */
async function task(): Promise<TaskRecord & { inbox: string }> {
  const repo = makeRepo();
  const record = fakeRecord(ID_1, repo);
  git(repo, "branch", record.branch, "main");
  await writeTask(record);
  return { ...record, inbox: join(caseDir, "task.inbox") };
}

/** A runner for `message` (default: the task's start), its fake `pi` playing `script` (null: the command's own steps). */
function startRunner(c: TaskRecord & { inbox: string }, script: string[] | null, message = c.start!) {
  const env = { ...process.env, FAKE_PI_SCRIPT: script === null ? undefined : JSON.stringify(script) };
  return Bun.spawn(["bun", RUNNER, c.id, c.sessionDir, c.sessionId, c.inbox, "coder", message], { env, stdout: "pipe", stderr: "pipe" });
}

/** The same command run by `runTaskCommand` in this process, which saves loading the runner's modules in a new one; its exit code. */
function runHere(c: TaskRecord & { inbox: string }, script: string[] | null, message = c.start!): Promise<number> {
  if (script === null) delete process.env.FAKE_PI_SCRIPT;
  else process.env.FAKE_PI_SCRIPT = JSON.stringify(script);
  return runTaskCommand(c.id, c.sessionDir, c.sessionId, c.inbox, "coder", message);
}

/** A session in which the task rests in `state`, as an earlier command in another folder left it. */
function restingIn(c: TaskRecord, state: string) {
  mkdirSync(c.sessionDir, { recursive: true });
  const header = { type: "session", version: 3, id: c.sessionId, cwd: join(caseDir, "gone") };
  const settings = { branch: "main", maxRounds: 3 };
  const data = { title: "t", request: "r", settings, agents: TASK_AGENTS, branch: c.branch, mainBranch: "main", baseSha: git(c.repo, "rev-parse", "main") };
  const taskEntry = { type: "custom", customType: "factory-task", timestamp: "2026-01-01T00:00:00.000Z", data };
  const stateEntry = { type: "custom", customType: "factory-state", timestamp: "2026-01-01T00:00:00.000Z", data: { state, round: 1, reason: "earlier" } };
  const lines = [header, taskEntry, stateEntry].map((entry) => `${JSON.stringify(entry)}\n`).join("");
  writeFileSync(join(c.sessionDir, `2026-01-01T00-00-00-000Z_${c.sessionId}.jsonl`), lines);
}

const isEverySlotFree = async () => (await lookPiSlots()).slots.every((entry) => entry.owner === null);

describe("runner", () => {
  test("a task that settles while merging keeps the runner until it is done; its Pi is marked a task session", async () => {
    const c = await task();
    expect(await runHere(c, ["task", "answer", "run", "running", "wait", "merging", "appended", "settle", "wait", "done", "appended"])).toBe(0);
    expect([await stateOf(c), noted("settled").length]).toEqual(["done", 1]);
    // The factory tool in that Pi offers only the actions that change nothing (`tool.ts`).
    expect(noted<{ taskSession?: string }>("env").at(-1)?.taskSession).toBe("1");
  }, 60_000);

  test("a start and a later retry each end once the task rests and pi settled; only the start records a launch, its system parts", async () => {
    const c = await task();
    // Both play their command's own steps, so one host serves them: it keeps the environment it started with.
    expect(await runHere(c, null)).toBe(0);
    expect([await stateOf(c), noted("settled").length]).toEqual(["blocked", 1]);
    expect(await runHere(c, null, "/factory retry")).toBe(0);
    expect([await stateOf(c), noted("settled").length]).toEqual(["blocked", 2]);
    expect(noted("state")).toEqual(["running", "blocked", "running", "blocked"]);
    const launches = await readAgentContexts({ dir: c.sessionDir, id: c.sessionId });
    expect(launches.map((launch) => launch.role)).toEqual(["coder"]);
    expect(launches[0]!.parts.length).toBeGreaterThan(0);
    expect(launches[0]!.parts.every((part) => part.stable && part.text !== "")).toBe(true);
  }, 60_000);

  test("streamed events cause no read of the session's state; a state recorded and signalled after them ends the run before the slow tick", async () => {
    const streamedEventCount = 20;
    const c = await task();
    const stateReads = spyOn(sessionInbox, "readFactoryStates");
    try {
      const stream = Array.from({ length: streamedEventCount }, () => ["appended", "wait"]).flat();
      const run = runHere(c, ["task", "answer", "run", "running", "wait", ...stream, "merging", "settle"]);
      await until(() => noted("state").includes("running"));
      const readsBeforeStream = stateReads.mock.calls.length;
      await until(() => noted("state").includes("merging"));
      // What is left is the start of the run and the slow tick.
      expect(stateReads.mock.calls.length - readsBeforeStream).toBeLessThan(streamedEventCount / 2);

      // Pi is idle and the task merges: only the slow tick still reads, so the next one is a whole interval away.
      await until(() => noted("settled").length === 1);
      await Bun.sleep(CHECK_INTERVAL_MS / 4);
      const readsAtIdle = stateReads.mock.calls.length;
      await until(() => stateReads.mock.calls.length > readsAtIdle);
      const readsAtTick = stateReads.mock.calls.length;
      const recordedAtMs = Date.now();
      const blocked = { type: "custom", customType: "factory-state", timestamp: new Date().toISOString(), data: { state: "blocked", round: 1, reason: "gates" } };
      appendFileSync((await sessionFile({ dir: c.sessionDir, id: c.sessionId }))!, `${JSON.stringify(blocked)}\n`);
      signalTaskChanged(c.id);
      await until(() => stateReads.mock.calls.length > readsAtTick);
      expect(Date.now() - recordedAtMs).toBeLessThan(CHECK_INTERVAL_MS / 2);
      expect(await run).toBe(0);
    } finally {
      stateReads.mockRestore();
    }
  }, 30_000);

  test("a prompt pi did not handle as a command (no factory plugin): exits 1 and frees the slot", async () => {
    const c = await task();
    expect(await startRunner(c, ["answer:started", "run", "settle"]).exited).toBe(1);
    expect(await isEverySlotFree()).toBe(true);
  }, 15_000);

  test("an inbox line appended during the run is sent once, the work on the branch and the slot free once the task rests; one left after it is all the next runner sends", async () => {
    const c = await task();
    restingIn(c, "blocked");
    // Rests blocked, settled later.
    const script = ["answer:started", "run", "running", "fix", "followup", "blocked", "appended", "wait", "settle"];
    const run = runHere(c, script, "go on");
    await until(() => noted("state").includes("running"));
    appendFileSync(c.inbox, `${JSON.stringify({ text: "use tabs" })}\n`);
    expect(await run).toBe(0);
    expect([noted("coder"), await stateOf(c), noted("settled").length]).toEqual([["use tabs"], "blocked", 1]);
    expect(readFileSync(`${c.inbox}.read`, "utf8").trim()).toBe(String(readFileSync(c.inbox).length));
    expect(git(c.repo, "show", `refs/heads/${c.branch}:fix.txt`)).toBe("fixed in round 1");
    expect(await isEverySlotFree()).toBe(true);

    appendFileSync(c.inbox, `${JSON.stringify({ text: "use spaces" })}\n`);
    expect(await runHere(c, script, "go on")).toBe(0);
    expect(noted("coder")).toEqual(["use tabs", "use spaces"]);
  }, 20_000);

  test("work an index.lock kept from being committed is on the branch after the next lease of its folder", async () => {
    const c = await task();
    restingIn(c, "blocked");
    const run = runHere(c, ["answer:started", "run", "running", "fix", "followup", "blocked", "settle"], "go on");
    await until(() => noted("state").includes("running"));
    const { dir } = (await lookPiSlots()).slots[0]!.slot;
    await until(() => existsSync(join(dir, "fix.txt")));
    const indexLock = join(git(dir, "rev-parse", "--absolute-git-dir"), "index.lock");
    writeFileSync(indexLock, "");
    appendFileSync(c.inbox, `${JSON.stringify({ text: "finish" })}\n`);
    expect(await run).toBe(0);
    expect(await isEverySlotFree()).toBe(true);

    rmSync(indexLock);
    const next = (await acquireSlot({ repo: c.repo, checkout: { commit: "main" }, owner: { kind: "wave", id: "w1" }, prefer: dir, stop: () => false, saveDeadHolderWork: saveDeadTaskWork }))!;

    expect(next.slot.dir).toBe(dir);
    expect(git(c.repo, "show", `refs/heads/${c.branch}:fix.txt`)).toBe("fixed in round 1");
    await next.release();
  }, 20_000);

  // SIGTERM reaches a real process; SIGINT only its handler here, in this process.
  for (const signal of ["SIGTERM", "SIGINT"] as const) {
    test(`${signal}: aborts the run, the runner ends and its slot is free`, async () => {
      const c = await task();
      const script = ["task", "answer", "run", "running", "hold"];
      const isRealSignal = signal === "SIGTERM";
      const runner = isRealSignal ? startRunner(c, script) : { kill: () => process.emit(signal, signal), exited: runHere(c, script) };
      await until(() => noted("state").includes("running"));
      runner.kill(signal);
      await runner.exited;
      expect(noted<{ type: string }>("rpc").some((command) => command.type === "abort")).toBe(true);
      expect(await isEverySlotFree()).toBe(true);
    }, 20_000);
  }
});

describe("taskLaunch", () => {
  test("takes the start payload's settings and agents, else the recorded factory-task entry's", async () => {
    const recorded = fakeRecord(ID_1, caseDir);
    const settings = { branch: "main", maxRounds: 3, lane: "fast" };
    const agents = (thinking: string) => ({ coder: { tier: "small", model: "a/b", thinking } });
    mkdirSync(recorded.sessionDir, { recursive: true });
    const header = JSON.stringify({ type: "session", version: 3, id: recorded.sessionId, cwd: caseDir });
    const data = { title: "t", request: "r", settings, agents: agents("high"), branch: "b", mainBranch: "main", baseSha: "0".repeat(40) };
    const entry = JSON.stringify({ type: "custom", customType: "factory-task", timestamp: "2026-01-01T00:00:00.000Z", data });
    writeFileSync(join(recorded.sessionDir, `2026-01-01T00-00-00-000Z_${recorded.sessionId}.jsonl`), `${header}\n${entry}\n`);
    const start = `/factory start ${JSON.stringify({ title: "t", request: "r", settings, agents: agents("low") })}`;
    const unrecorded = fakeRecord(ID_2, caseDir);
    const state = JSON.stringify({ type: "custom", customType: "factory-state", timestamp: "2026-01-01T00:00:00.000Z", data: { state: "running", round: 1, reason: "r" } });
    writeFileSync(join(unrecorded.sessionDir, `2026-01-01T00-00-00-000Z_${unrecorded.sessionId}.jsonl`), `${state}\n`);

    expect(await taskLaunch(recorded.sessionDir, recorded.sessionId, start)).toMatchObject({ settings: { lane: "fast" }, agents: { coder: { thinking: "low" } } });
    expect(await taskLaunch(recorded.sessionDir, recorded.sessionId, "a follow-up")).toMatchObject({ settings: { lane: "fast" }, agents: { coder: { thinking: "high" } } });
    expect(await taskLaunch(unrecorded.sessionDir, unrecorded.sessionId, "a follow-up")).toBeUndefined();
  });
});

describe("sendCommand", () => {
  test("starts the runner detached, its output in the task's log, hands it the task lock, and it ends with a cancelled task at rest without waiting for a run", async () => {
    const record = await task();
    restingIn(record, "blocked");
    await lockTask(record.id);
    await sendCommand(record, "/factory cancel");
    expect(existsSync(taskLogPath(record.id))).toBe(true);
    expect(readFileSync(taskLockPath(record.id), "utf8")).not.toStartWith(`${process.pid} `);
    await until(async () => (await stateOf(record)) === "cancelled");
    expect(noted("prompt")).toEqual(["/factory cancel"]);
    await until(() => !existsSync(taskLockPath(record.id)));
  }, 15_000);
});
