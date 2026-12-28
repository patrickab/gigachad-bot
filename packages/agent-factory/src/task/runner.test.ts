/**
 * The task's runner (`runner.ts`) with a thread coder of the fake Pi engine. Most tests run its command in this process;
 * what only a process of its own shows (a real signal, the detached start) starts one.
 */
import { afterEach, beforeEach, describe, expect, setSystemTime, test } from "bun:test";
import { appendFileSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { git, playQuota, until } from "../base/base-test-kit.ts";
import { caseDir, fakeRecord, ID_1, ID_2, makeRepo, setMachine, stateOf, TASK_AGENTS, useCoreFixture } from "./core-test-kit.ts";
import { busyUntilAborted, failingTurn, fakePiPrompt, reply, streamedText, writeFileToolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import { sessionThread } from "../agents/agent-runs.ts";
import { pendingMessages } from "../agents/message-client.ts";
import { transcriptItems } from "../agents/thread-transcript.ts";
import { connectEngine } from "../base/engine.ts";
import { sessionFolder } from "../base/session-move.ts";
import { readAgentContexts } from "../agents/agent-contexts.ts";
import { sendCommand } from "./launch.ts";
import { acquireSlot, lookPiSlots } from "../pool/pi-slots.ts";
import { saveDeadTaskWork } from "./prepare-branch.ts";
import { runTaskCommand, taskLaunch } from "./runner.ts";
import { RATE_LIMIT_WAIT_REASON } from "../answers.ts";
import { lastFactoryState } from "./session-inbox.ts";
import { lockTask, taskLockPath, taskLogPath, writeTask, type TaskRecord, requestCancel, isCancelRequested } from "./tasks.ts";
import { coderSeat } from "../wave/coder-seat.ts";
import { useInProcessAgents, useInProcessPools } from "../wave/in-process-agents-test-kit.ts";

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

describe("runner with a thread coder", () => {
  const agents = useInProcessAgents();
  beforeEach(() => agents.isolated());
  // After `isolated`, which points the client at the tool server: that one would start runners of its own.
  useInProcessPools();

  const THREAD_TEST_TIMEOUT_MS = 90_000;
  const CODER = { coder: { tier: "big", model: "fake/echo", thinking: null } };

  /** `task()` whose thread coder is started with `request`, in the fast lane with the round and merge gates given. */
  async function threadTask(request: string, roundGates: string[][] = [], mergeGates: string[][] = []) {
    const c = await task();
    writeFileSync(join(c.repo, "factory.yaml"), Bun.YAML.stringify({ task_gates: roundGates, gates: mergeGates }));
    git(c.repo, "commit", "--quiet", "--all", "-m", "gates");
    git(c.repo, "branch", "--force", c.branch, "main");
    const settings = { branch: "main", maxRounds: 3, lane: "fast" };
    return { ...c, start: `/factory start ${JSON.stringify({ title: "feat: add b", request, settings, agents: CODER })}` };
  }

  const run = (c: TaskRecord & { inbox: string; start?: string }, message = c.start!) => runTaskCommand(c.id, c.sessionDir, c.sessionId, c.inbox, "coder", message);
  const sessionOf = (c: TaskRecord) => ({ dir: c.sessionDir, id: c.sessionId });
  const workFile = (c: TaskRecord, name: string) => join(sessionFolder(sessionOf(c)), name);
  /** The texts of the thread's user messages. */
  const userMessages = async (c: TaskRecord) => {
    const items = await transcriptItems((await connectEngine(() => {}))!, (await sessionThread(sessionOf(c)))!);
    return items.flatMap((item) => (item.type === "user" ? item.content.flatMap((part) => (part.type === "text" ? [part.text] : [])) : []));
  };
  const pause = () => streamedText(["one ", "two ", "three ", "four"], { pauseMs: 500 });

  test(
    "a task whose turn ended while it merges keeps the runner until it is done",
    async () => {
      const released = join(caseDir, "merge-released");
      const heldGate = ["bash", "-c", `while [ ! -f '${released}' ]; do sleep 0.1; done`];
      const c = await threadTask(fakePiPrompt(writeFileToolCall("b.txt", "b\n"), reply("added b")), [], [heldGate]);
      let isRunnerEnded = false;
      const running = run(c).finally(() => (isRunnerEnded = true));
      await until(async () => (await stateOf(c)) === "merging");
      expect(isRunnerEnded).toBe(false);
      writeFileSync(released, "");
      expect(await running).toBe(0);
      expect(await stateOf(c)).toBe("done");
    },
    THREAD_TEST_TIMEOUT_MS,
  );

  test(
    "a round whose gates fail opens another; one without a change rests the task with its slot free, and a message's round that passes them lands it; only the start records a launch, its system parts",
    async () => {
      const c = await threadTask(fakePiPrompt(writeFileToolCall("b.txt", "b\n"), reply("added b")), [["test", "-f", "fix.txt"]]);
      expect(await run(c)).toBe(0);
      expect([await stateOf(c), await isEverySlotFree()]).toEqual(["blocked", true]);
      const thread = await sessionThread(sessionOf(c));

      expect(await run(c, fakePiPrompt(writeFileToolCall("fix.txt", "fixed\n"), reply("fixed")))).toBe(0);
      expect(await stateOf(c)).toBe("done");
      expect(git(c.repo, "show", "main:b.txt")).toBe("b");
      expect(await sessionThread(sessionOf(c))).toBe(thread);
      const launches = await readAgentContexts(sessionOf(c));
      expect(launches.map((launch) => launch.role)).toEqual(["coder"]);
      const systemParts = launches[0]!.parts.filter((part) => part.stable);
      expect(systemParts.length).toBeGreaterThan(0);
      expect(systemParts.every((part) => part.text !== "")).toBe(true);
    },
    THREAD_TEST_TIMEOUT_MS,
  );

  test(
    "an inbox line appended during the run is sent once, the work on the branch and the slot free once the task rests; one left after it is all the next runner sends",
    async () => {
      const c = await threadTask(fakePiPrompt(writeFileToolCall("fix.txt", "fixed\n"), pause(), reply("added")), [["false"]]);
      const running = run(c);
      await until(() => existsSync(workFile(c, "fix.txt")));
      appendFileSync(c.inbox, `${JSON.stringify({ text: "use tabs" })}\n`);
      expect(await running).toBe(0);
      expect(await stateOf(c)).toBe("blocked");
      expect(readFileSync(`${c.inbox}.read`, "utf8").trim()).toBe(String(readFileSync(c.inbox).length));
      expect(git(c.repo, "show", `refs/heads/${c.branch}:fix.txt`)).toBe("fixed");
      expect(await isEverySlotFree()).toBe(true);

      appendFileSync(c.inbox, `${JSON.stringify({ text: "use spaces" })}\n`);
      expect(await run(c, "go on")).toBe(0);
      const sent = (await userMessages(c)).filter((text) => text.startsWith("use "));
      expect(sent).toEqual(["use tabs", "use spaces"]);
    },
    THREAD_TEST_TIMEOUT_MS,
  );

  test(
    "an older release's argument and inbox line, each with its sender line, reach the coder once through its pool, the inbox offset stored",
    async () => {
      const c = await threadTask(fakePiPrompt(writeFileToolCall("fix.txt", "fixed\n"), reply("added")), [["false"]]);
      expect(await run(c)).toBe(0);
      appendFileSync(c.inbox, `${JSON.stringify({ text: "From your orchestrator:\nUSE-SPACES" })}\n`);
      expect(await run(c, "From the supervisor:\nUSE-TABS")).toBe(0);

      const seat = (await coderSeat(c))!;
      expect(readFileSync(`${c.inbox}.read`, "utf8").trim()).toBe(String(readFileSync(c.inbox).length));
      expect(await pendingMessages(seat.post)).toEqual([]);
      const read = (await userMessages(c)).join("\n");
      expect(["USE-TABS", "USE-SPACES", "The supervisor wrote this message"].map((text) => read.split(text).length - 1)).toEqual([1, 1, 1]);
      expect(read).not.toContain("From the supervisor:");
    },
    THREAD_TEST_TIMEOUT_MS,
  );

  test(
    "work an index.lock kept from being committed is on the branch after the next lease of its folder",
    async () => {
      const c = await threadTask(fakePiPrompt(writeFileToolCall("fix.txt", "fixed\n"), pause(), reply("added")), [["false"]]);
      const running = run(c);
      await until(() => existsSync(workFile(c, "fix.txt")));
      const { dir } = (await lookPiSlots()).slots[0]!.slot;
      const indexLock = join(git(dir, "rev-parse", "--absolute-git-dir"), "index.lock");
      writeFileSync(indexLock, "");
      expect(await running).toBe(0);
      expect(await isEverySlotFree()).toBe(true);

      rmSync(indexLock);
      const next = (await acquireSlot({ repo: c.repo, checkout: { commit: "main" }, owner: { kind: "wave", id: "w1" }, prefer: dir, stop: () => false, saveDeadHolderWork: saveDeadTaskWork }))!;

      expect(next.slot.dir).toBe(dir);
      expect(git(c.repo, "show", `refs/heads/${c.branch}:fix.txt`)).toBe("fixed");
      await next.release();
    },
    THREAD_TEST_TIMEOUT_MS,
  );

  test(
    "sendCommand starts the runner detached, its output in the task's log, hands it the task lock, and it ends with a cancelled task at rest without waiting for a run",
    async () => {
      const record = await task();
      restingIn(record, "blocked");
      await lockTask(record.id);
      await sendCommand(record, "/factory cancel");
      expect(existsSync(taskLogPath(record.id))).toBe(true);
      expect(readFileSync(taskLockPath(record.id), "utf8")).not.toStartWith(`${process.pid} `);
      await until(async () => (await stateOf(record)) === "cancelled");
      await until(() => !existsSync(taskLockPath(record.id)));
      expect(await sessionThread(sessionOf(record))).toBeNull();
    },
    THREAD_TEST_TIMEOUT_MS,
  );

  describe("a coder that hit a used-up limit", () => {
    const MINUTE_MS = 60_000;
    let quota: ReturnType<typeof playQuota>;
    afterEach(() => {
      quota.mockRestore();
      setSystemTime();
    });

    /** Runs a coder that writes `file` and hits a limit that resets in `resetMinutes`, until it waits. */
    async function waitingCoder(file: string, resetMinutes: number) {
      const resetsAt = new Date(Date.now() + resetMinutes * MINUTE_MS).toISOString();
      quota = playQuota({ reports: [{ provider: "fake", limits: [{ window: "5h", usedPercent: 100, resetsAt }] }] });
      const c = await threadTask(fakePiPrompt(writeFileToolCall(file, "b\n"), failingTurn("429 rate_limit_error")));
      const running = run(c);
      await until(async () => (await lastFactoryState(c.sessionDir, c.sessionId))?.reason.startsWith(`${RATE_LIMIT_WAIT_REASON} until 2`) === true);
      return { c, running };
    }
    const cancel = (c: { inbox: string }) => appendFileSync(c.inbox, `${JSON.stringify({ text: "/factory cancel" })}\n`);

    test(
      "waits without its slot, which another holder may use, and lands its work after the reset",
      async () => {
        const { c, running } = await waitingCoder("b.txt", 60);
        await until(isEverySlotFree);
        expect(existsSync(sessionFolder(sessionOf(c)))).toBe(false);
        const { dir } = (await lookPiSlots()).slots[0]!.slot;
        const other = (await acquireSlot({ repo: c.repo, checkout: { commit: "main" }, owner: { kind: "wave", id: "w1" }, prefer: dir, stop: () => false, saveDeadHolderWork: saveDeadTaskWork }))!;
        expect(other.slot.dir).toBe(dir);

        setSystemTime(new Date(Date.now() + 70 * MINUTE_MS));
        expect(await running).toBe(0);
        expect(await stateOf(c)).toBe("done");
        expect(git(c.repo, "show", "main:b.txt")).toBe("b");
        expect((await userMessages(c)).filter((text) => text.includes(".factory-scratch` may be gone"))).toHaveLength(1);
        await other.release();
        expect(await isEverySlotFree()).toBe(true);
      },
      THREAD_TEST_TIMEOUT_MS,
    );

    test(
      "a cancel ends the wait without a slot",
      async () => {
        const { c, running } = await waitingCoder("b.txt", 60);
        await until(isEverySlotFree);
        cancel(c);
        expect(await running).toBe(0);
        expect(await stateOf(c)).toBe("cancelled");
        expect(git(c.repo, "show", `refs/heads/${c.branch}:b.txt`)).toBe("b");
      },
      THREAD_TEST_TIMEOUT_MS,
    );

    test(
      "a cancel after the reset ends its queue for a slot",
      async () => {
        setMachine({ agentSlots: 1 });
        const { c, running } = await waitingCoder("b.txt", 60);
        await until(isEverySlotFree);
        const other = (await acquireSlot({ repo: c.repo, checkout: { commit: "main" }, owner: { kind: "wave", id: "w1" }, stop: () => false, saveDeadHolderWork: saveDeadTaskWork }))!;
        setSystemTime(new Date(Date.now() + 70 * MINUTE_MS));
        await until(async () => (await lookPiSlots()).waiting.some((owner) => owner.id === c.id));
        cancel(c);
        expect(await running).toBe(0);
        expect(await stateOf(c)).toBe("cancelled");
        await other.release();
      },
      THREAD_TEST_TIMEOUT_MS,
    );

    const kept: [name: string, file: string, resetMinutes: number][] = [
      ["for a short wait", "b.txt", 5],
      ["while a protected file stays uncommitted", ".factory/b.txt", 60],
    ];
    for (const [name, file, resetMinutes] of kept) {
      test(
        `keeps its slot ${name}, until it is cancelled`,
        async () => {
          const { c, running } = await waitingCoder(file, resetMinutes);
          // Longer than giving the slot up takes.
          await Bun.sleep(2000);
          expect(await isEverySlotFree()).toBe(false);
          expect(readFileSync(workFile(c, file), "utf8")).toBe("b\n");
          cancel(c);
          expect(await running).toBe(0);
          expect([await stateOf(c), await isEverySlotFree()]).toEqual(["cancelled", true]);
        },
        THREAD_TEST_TIMEOUT_MS,
      );
    }
  });

  for (const start of ["a run's end", "the reviewer's verdict"]) {
    test(
      `a runner stopped for a cancel ends only once the merge started by ${start} is settled`,
      async () => {
        const holding = join(caseDir, "gate-holds");
        const heldGate = ["bash", "-c", `touch '${holding}'; sleep 600`];
        const isReviewed = start === "the reviewer's verdict";
        // The rounds of the task at rest ran `gates`, so its merge repeats only `task_gates`.
        const gates: [string[][], string[][]] = isReviewed ? [[heldGate], []] : [[], [heldGate]];
        const c = await threadTask(fakePiPrompt(writeFileToolCall("b.txt", "b\n"), reply("added b")), ...gates);
        if (isReviewed) {
          git(c.repo, "checkout", "--quiet", c.branch);
          writeFileSync(join(c.repo, "b.txt"), "b\n");
          git(c.repo, "add", "-A");
          git(c.repo, "commit", "--quiet", "-m", "feat: add b");
          git(c.repo, "checkout", "--quiet", "main");
          restingIn(c, "reviewing");
        }
        const running = isReviewed ? run(c, `/factory reviewed ${JSON.stringify({ round: 1, review: null })}`) : run(c);
        await until(() => existsSync(holding));
        await requestCancel(c.id);
        process.emit("SIGTERM", "SIGTERM");
        await running;
        expect(await stateOf(c)).toBe("cancelled");
      },
      THREAD_TEST_TIMEOUT_MS,
    );
  }

  test(
    "a runner that ends completes the cancel its dead caller asked for",
    async () => {
      const record = await task();
      restingIn(record, "blocked");
      await requestCancel(record.id);
      await lockTask(record.id);
      await sendCommand(record, "/factory messages");
      await until(() => !existsSync(taskLockPath(record.id)));
      expect([await stateOf(record), isCancelRequested(record.id)]).toEqual(["cancelled", false]);
    },
    THREAD_TEST_TIMEOUT_MS,
  );

  // SIGTERM reaches a real process; SIGINT only its handler here, in this process.
  for (const signal of ["SIGTERM", "SIGINT"] as const) {
    test(
      `${signal}: interrupts the turn, the runner ends and its slot is free`,
      async () => {
        const c = await threadTask(fakePiPrompt(writeFileToolCall("fix.txt", "fixed\n"), busyUntilAborted()));
        const isRealSignal = signal === "SIGTERM";
        const spawned = () => Bun.spawn(["bun", RUNNER, c.id, c.sessionDir, c.sessionId, c.inbox, "coder", c.start!], { env: process.env, stdout: "pipe", stderr: "pipe" });
        const runner = isRealSignal ? spawned() : { kill: () => process.emit(signal, signal), exited: run(c) };
        await until(() => existsSync(workFile(c, "fix.txt")));
        runner.kill(signal);
        await runner.exited;
        const engine = (await connectEngine(() => {}))!;
        expect((await engine.getSession((await sessionThread(sessionOf(c)))!)).status).not.toBe("running");
        expect(await isEverySlotFree()).toBe(true);
      },
      THREAD_TEST_TIMEOUT_MS,
    );
  }
});
