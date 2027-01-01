/**
 * A session's summary (`task-views.ts`): the coder's hand-over in force, whether it leaves something open and its answers
 * to findings (`summarize`, contract coder-hand-over), and when a new process answers it from its stored copy
 * (`sessionSummary`), a thread session's by its activity marker; since when a thread coder is silent (`taskLook`);
 * how a task reads whose launch is under way or died; which tasks the default listing holds (`currentTasks`); a thread
 * coder's timeline (`taskTimeline`).
 */
import { afterAll, expect, setSystemTime, test } from "bun:test";
import { appendFileSync, mkdirSync, mkdtempSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import type { FindingAnswer } from "agent-definitions/contracts";
import type { HarnessId, ModelId, SessionId } from "harness-bridge";
import { fakePiPrompt, reply } from "../../../harness-bridge/test/support/fakePi.ts";
import { recordSessionThread, sessionFile, sessionThread } from "../agents/agent-runs.ts";
import { threadActivityPath } from "../agents/thread-transcript.ts";
import { closeEngine, connectEngine } from "../base/engine.ts";
import { agentConfigPath } from "../base/settings.ts";
import { fakePiEngine } from "../base/base-test-kit.ts";
import { caseDir, fakeRecord, handOverEntry, hangingThread, ID_1, ID_2, runnerHolding, stateEntry, TASK_ENTRY, useCoreFixture, writeSession } from "./core-test-kit.ts";
import { liveRunners } from "./launch.ts";
import { currentTasks, sessionSummary, summarize, taskLook, tasksIn, taskTimeline } from "./task-views.ts";
import type { TimelineEntry } from "../answers.ts";
import { COMMIT_ASK_TYPE } from "./state.ts";
import { lockTask, taskLockPath, writeTask, type TaskRecord } from "./tasks.ts";
import type { State } from "../answers.ts";

useCoreFixture();

const assistant = (text: string) => ({ type: "message", timestamp: "t", message: { role: "assistant", content: [{ type: "text", text }], stopReason: "stop" } });
const summaryOf = (...entries: object[]) => summarize(entries as Record<string, unknown>[]);
const question = { type: "custom", customType: "factory-question", timestamp: "t", data: { text: "Which?" } };
const answered = (finding: string, answer: FindingAnswer["answer"], reason = "why") => ({ finding, answer, reason });

test("the last hand-over is in force, before the coder's reply to its call, and takes the place of the last message", () => {
  const first = handOverEntry({ done: "FIRST" });
  const second = handOverEntry({ done: "SECOND" });
  const cases: [string, object[], { inForce: string | null; last: string }][] = [
    ["a reply after the accepted call", [assistant("Handed over."), first], { inForce: "FIRST", last: "FIRST" }],
    ["a further hand-over", [first, assistant("Handed over again."), second], { inForce: "SECOND", last: "SECOND" }],
    ["a message of a later run", [first, assistant("LATER")], { inForce: "FIRST", last: "LATER" }],
    ["a question", [first, assistant("ASKED"), question], { inForce: null, last: "ASKED" }],
    ["a hand-over after the answer", [first, question, assistant("ok"), second], { inForce: "SECOND", last: "SECOND" }],
  ];
  for (const [name, entries, { inForce, last }] of cases) {
    const { handoff, lastMessage } = summaryOf(...entries);
    expect([name, handoff?.includes(inForce ?? "") ?? null, lastMessage?.includes(last)]).toEqual([name, inForce === null ? null : true, true]);
    if (inForce === "SECOND") expect(handoff).not.toContain("FIRST");
  }
});

test("a hand-over leaves something open by an open point, unfinished work or a finding that is not fixed", () => {
  const cases: [string, object[], boolean][] = [
    ["no hand-over", [], true],
    ["nothing open", [handOverEntry({ done: "Open points: many", deviations: [{ text: "d", reason: "r" }], not_verified: ["n"] })], false],
    ["an open point", [handOverEntry({ open_points: ["the docs"] })], true],
    ["unfinished work", [handOverEntry({ unfinished: { files: [], next_steps: [] } })], true],
    ["fixed findings", [handOverEntry({ findings: [answered("p1", "fixed")] })], false],
    ["a rejected finding", [handOverEntry({ findings: [answered("p1", "fixed"), answered("p2", "rejected")] })], true],
    ["a finding left open", [handOverEntry({ findings: [answered("p1", "left_open")] })], true],
    ["a finding an earlier hand-over rejected", [handOverEntry({ findings: [answered("p1", "rejected")] }), handOverEntry({})], true],
    ["closed by the next hand-over", [handOverEntry({ open_points: ["the docs"] }), handOverEntry({})], false],
    ["a question after it", [handOverEntry({}), question], true],
  ];
  for (const [name, entries, expected] of cases) expect([name, summaryOf(...entries).hasOpenPoints]).toEqual([name, expected]);
});

test("prose is no hand-over however it is worded: its open points are unknown", () => {
  for (const text of ["Done.\nHandoff\nB is built.\nOpen points: none", "Handoff: B needs x.", "Done.", '{"done": "x", "open_points": []}']) {
    expect(summaryOf(assistant(text))).toMatchObject({ lastMessage: text, handoff: null, handoffAt: null, hasOpenPoints: true, findingAnswers: [] });
  }
});

test("the last answer to a finding holds over all hand-overs, also past a question, and stands in the text", () => {
  const { findingAnswers, handoff } = summaryOf(
    handOverEntry({ findings: [answered("p1", "left_open", "OLD"), answered("p2", "rejected", "KEPT")] }),
    question,
    handOverEntry({ findings: [answered("p1", "fixed", "NEW")] }),
  );
  expect(findingAnswers).toEqual([answered("p1", "fixed", "NEW"), answered("p2", "rejected", "KEPT")]);
  for (const reason of ["NEW", "KEPT"]) expect(handoff).toContain(reason);
  expect(handoff).not.toContain("OLD");
});

test("a hand-over's text holds every filled field", () => {
  const { handoff } = summaryOf(
    handOverEntry({
      done: "DONE",
      found: ["FOUND"],
      answers: [{ question: "QUESTION", answer: "ANSWER" }],
      deviations: [{ text: "DEVIATION", reason: "DEVIATION-REASON" }],
      not_verified: ["UNVERIFIED"],
      open_points: ["OPEN"],
      findings: [answered("p1", "rejected", "FINDING-REASON")],
      unfinished: { files: [{ path: "a.ts", state: "FILE-STATE" }], next_steps: ["NEXT-STEP"] },
      changes: ["CHANGE"],
    }),
  );
  for (const part of ["DONE", "CHANGE", "FOUND", "QUESTION", "ANSWER", "DEVIATION", "DEVIATION-REASON", "UNVERIFIED", "OPEN", "p1", "rejected", "FINDING-REASON", "a.ts", "FILE-STATE", "NEXT-STEP"]) expect(handoff).toContain(part);
});

test("a hand-over's time is the first one's since the last question, through later rounds", () => {
  const first = [handOverEntry({}, "t1"), handOverEntry({}, "t2")];
  expect(summaryOf(...first).handoffAt).toBe("t1");
  expect(summaryOf(...first, question).handoffAt).toBeNull();
  expect(summaryOf(...first, question, handOverEntry({}, "t3")).handoffAt).toBe("t3");
});

test("the answer to the commit message ask is not the last message", () => {
  const { lastMessage } = summaryOf(assistant("REPORT"), { type: "custom_message", customType: COMMIT_ASK_TYPE, timestamp: "t" }, assistant("feat: add x"));
  expect(lastMessage).toBe("REPORT");
});

test("the timeline shows a hand-over as the coder's words", async () => {
  const record = fakeRecord(ID_1, caseDir);
  writeSession(record, [TASK_ENTRY, handOverEntry({ done: "BUILT" })]);
  const { entries } = await taskTimeline(record, 0);
  expect(entries.at(-1)).toMatchObject({ kind: "coder", data: { text: expect.stringContaining("BUILT") } });
});

test("the timeline publishes a review's findings of both forms with text, id and claim", async () => {
  const place = { file: "src/a.ts", line: 3, severity: "minor" };
  const current = { ...place, id: "0a1b2c3d", claim: "NEW", failing_scenario: null, fix: "fix it" };
  const older = { ...place, text: "OLD" };
  const record = fakeRecord(ID_1, caseDir);
  writeSession(record, [TASK_ENTRY, { type: "custom", customType: "factory-review", timestamp: "t", data: { round: 1, findings: [current, older] } }]);

  const { entries } = await taskTimeline(record, 0);

  expect(entries.at(-1)).toMatchObject({
    kind: "review",
    data: { findings: [{ id: "0a1b2c3d", claim: "NEW", text: "NEW\n\nFix: fix it" }, { id: expect.any(String), claim: "OLD", text: "OLD" }] },
  });
});

test("a thread's activity is what it did or started on, not what the factory wrote into its log or its running turn", () => {
  const threadMessage = (turn: string, role: string, timestamp: string) => ({ type: "message", turn, timestamp, message: { role, content: [] } });
  const factoryEntry = (customType: string, data: object, timestamp: string) => ({ type: "custom", customType, data, timestamp });
  const hung = [threadMessage("turn-1", "user", "t1"), threadMessage("turn-1", "assistant", "t2"), threadMessage("turn-1", "toolResult", "t3")];
  const cases: [string, object[], string | null][] = [
    ["its last tool result", hung, "t3"],
    ["a logged message", [...hung, factoryEntry("factory-message", { text: "still there?" }, "t4")], "t3"],
    ["messages steered into its turn", [...hung, threadMessage("turn-1", "user", "t4"), threadMessage("turn-1", "user", "t5")], "t3"],
    ["a message that opens its next turn", [...hung, threadMessage("turn-2", "user", "t4")], "t4"],
    ["a run that starts", [...hung, factoryEntry("factory-state", { state: "running", round: 2, reason: "message" }, "t4")], "t4"],
    ["a run that rests", [...hung, factoryEntry("factory-state", { state: "blocked", round: 1, reason: "gates" }, "t4")], "t3"],
    ["nothing yet", [], null],
  ];
  for (const [name, entries, expected] of cases) expect([name, summarize(entries as Record<string, unknown>[]).threadActivityAt]).toEqual([name, expected]);
});

const scratch = mkdtempSync(join(tmpdir(), "factory-task-views-"));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));

const HOUR_MS = 3_600_000;
const line = (text: string) => `${JSON.stringify(assistant(text))}\n`;

/** A session `id` without a task state, its file last changed at `changedAt`. */
function sessionAt(id: string, changedAt: Date) {
  const dir = join(scratch, id);
  const path = join(dir, `t_${id}.jsonl`);
  mkdirSync(dir);
  const write = (text: string) => {
    writeFileSync(path, line(text));
    utimesSync(path, changedAt, changedAt);
  };
  return { session: { dir, id }, path, write };
}

/** The last message `sessionSummary` answers in a process of its own, which holds no summary in memory. */
function lastMessageInNewProcess(session: { dir: string; id: string }, agentDir = join(scratch, "agent")): string {
  const script = `import { sessionSummary } from ${JSON.stringify(join(import.meta.dirname, "task-views.ts"))};
    import { closeEngine } from ${JSON.stringify(join(import.meta.dirname, "..", "base", "engine.ts"))};
    console.log((await sessionSummary(${JSON.stringify(session)})).lastMessage);
    await closeEngine();`;
  const { stdout, stderr, exitCode } = Bun.spawnSync([process.execPath, "-e", script], { env: { ...process.env, PI_CODING_AGENT_DIR: agentDir } });
  if (exitCode !== 0) throw new Error(stderr.toString());
  return stdout.toString().trim();
}

test("a session without a task state is answered from its stored summary only at rest and without engine threads", () => {
  const hourAgo = new Date(Date.now() - HOUR_MS);
  const cases = [
    { id: "at-rest", changedAt: hourAgo, hasThread: false, answered: "old" },
    { id: "being-written", changedAt: new Date(), hasThread: false, answered: "new" },
    { id: "engine-thread", changedAt: hourAgo, hasThread: true, answered: "new" },
  ];
  for (const { id, changedAt, hasThread, answered } of cases) {
    const { session, write } = sessionAt(id, changedAt);
    write("old");
    if (hasThread) writeFileSync(join(session.dir, "thread.json"), JSON.stringify({ [id]: ["engine-session"] }));
    lastMessageInNewProcess(session);
    // The same size and mtime: only a process that parses the file sees the new text.
    write("new");
    expect([id, lastMessageInNewProcess(session)]).toEqual([id, answered]);
  }
});

test("a summary stored before the session got an engine thread is not answered", () => {
  const { session, write } = sessionAt("thread-later", new Date(Date.now() - HOUR_MS));
  write("old");
  lastMessageInNewProcess(session);
  writeFileSync(join(session.dir, "thread.json"), JSON.stringify({ [session.id]: ["engine-session"] }));
  write("new");
  expect(lastMessageInNewProcess(session)).toBe("new");
});

test("a stored summary is not answered once the session's file grew", () => {
  const { session, path, write } = sessionAt("grown", new Date(Date.now() - HOUR_MS));
  write("old");
  lastMessageInNewProcess(session);
  appendFileSync(path, line("added"));
  expect(lastMessageInNewProcess(session)).toBe("added");
});

/** Launches the task `record` up to its runner's start in a process of its own, which stays there; answers what that process sees. */
async function launchingProcess(record: TaskRecord): Promise<{ process: Bun.Subprocess; ownView: { running: boolean; interrupted: boolean } }> {
  const script = `import { taskLook } from ${JSON.stringify(join(import.meta.dirname, "task-views.ts"))};
    import { lockTaskForLaunch, writeTask } from ${JSON.stringify(join(import.meta.dirname, "tasks.ts"))};
    const record = ${JSON.stringify(record)};
    await lockTaskForLaunch(record.id);
    await writeTask(record);
    const { running, interrupted } = (await taskLook(record, null)).view;
    console.log(JSON.stringify({ running, interrupted }));
    setInterval(() => {}, 1000);`;
  const launching = Bun.spawn([process.execPath, "-e", script], { env: { ...process.env }, stdout: "pipe" });
  const { value } = await launching.stdout.getReader().read();
  return { process: launching, ownView: JSON.parse(new TextDecoder().decode(value)) };
}

test("a task whose launch is under way is starting, also for the launching process; once that process died it is interrupted and accepts a retry, also under the task's lock", async () => {
  const record = fakeRecord(ID_1, caseDir);
  const launching = await launchingProcess(record);
  try {
    expect(launching.ownView).toEqual({ running: true, interrupted: false });
    expect((await taskLook(record, null)).view).toMatchObject({ running: true, interrupted: false, state: null, actions: ["tasks.cancel"] });
    expect(await liveRunners(record)).toEqual([]);
  } finally {
    launching.process.kill("SIGKILL");
    await launching.process.exited;
  }

  const interrupted = { running: false, interrupted: true, actions: expect.arrayContaining(["tasks.retry", "tasks.cancel", "tasks.remove"]) };
  expect((await taskLook(record, null)).view).toMatchObject(interrupted);
  await lockTask(record.id);
  expect((await taskLook(record, null)).view).toMatchObject(interrupted);
});

test("the default listing holds unfinished tasks of any age, a listed wave's, and those outside waves that ended within 7 days", async () => {
  const daysAgo = (days: number) => new Date(Date.now() - days * 24 * HOUR_MS).toISOString();
  const cases: { name: string; state: State | null; wave: string | null; endedDaysAgo: number; isCurrent: boolean }[] = [
    { name: "old, blocked, outside waves", state: "blocked", wave: null, endedDaysAgo: 90, isCurrent: true },
    { name: "old, never started", state: null, wave: null, endedDaysAgo: 90, isCurrent: true },
    { name: "old, waiting, of an older wave", state: "waiting_answer", wave: "older-wave", endedDaysAgo: 90, isCurrent: true },
    { name: "done, of a listed wave", state: "done", wave: "listed-wave", endedDaysAgo: 90, isCurrent: true },
    { name: "done, outside waves, ended 6 days ago", state: "done", wave: null, endedDaysAgo: 6, isCurrent: true },
    { name: "done, of an older wave", state: "done", wave: "older-wave", endedDaysAgo: 2, isCurrent: false },
    { name: "done, outside waves, ended 8 days ago", state: "done", wave: null, endedDaysAgo: 8, isCurrent: false },
    { name: "cancelled, outside waves, ended 8 days ago", state: "cancelled", wave: null, endedDaysAgo: 8, isCurrent: false },
  ];
  for (const { name, state, wave, endedDaysAgo } of cases) {
    const record = { ...fakeRecord(crypto.randomUUID(), "/r"), title: name, wave, createdAt: daysAgo(100) };
    await writeTask(record);
    if (state !== null) writeSession(record, [TASK_ENTRY, { ...stateEntry(state), timestamp: daysAgo(endedDaysAgo) }]);
  }
  const titles = (records: TaskRecord[]) => records.map((record) => record.title).sort();
  const records = await tasksIn("/r", undefined);
  expect(titles(records)).toEqual(cases.map(({ name }) => name).sort());
  const currentNames = cases.filter(({ isCurrent }) => isCurrent).map(({ name }) => name);
  expect(titles(await currentTasks(records, new Set(["listed-wave"])))).toEqual(currentNames.sort());
});

const ENGINE_TEST_TIMEOUT_MS = 60_000;
const MINUTE_MS = 60_000;

/** A new thread of `session` on the configured engine; answers a function that has it answer `text`, which marks nothing. */
async function answeringThread(session: { dir: string; id: string }): Promise<(text: string) => Promise<void>> {
  const engine = (await connectEngine(() => {}))!;
  const agent = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
  const thread = (await engine.createSession({ agent, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace: caseDir })).id;
  mkdirSync(session.dir, { recursive: true });
  await recordSessionThread(session, thread);
  return async (text) => {
    await engine.awaitTurn(await engine.send(thread, { message: [{ type: "text", text: fakePiPrompt(reply(text)) }] }));
  };
}

/** Writes the session's activity marker as of `at`. */
function markActivity(sessionId: string, at: Date): void {
  const path = threadActivityPath(sessionId);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, "");
  utimesSync(path, at, at);
}

/** The last message this process answers and a new one does. */
const answeredMessages = async (session: { dir: string; id: string }) => [(await sessionSummary(session)).lastMessage, lastMessageInNewProcess(session, join(caseDir, "agent"))];

test(
  "with a marker a thread session is read from the engine again only after its marker, file or threads changed or after 60 s; without one on every look",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml());
      const scout = { dir: join(caseDir, "scout"), id: "scout-session" };
      const record = fakeRecord(ID_1, caseDir);
      const coderLog = writeSession(record, [TASK_ENTRY, stateEntry("running")]);
      const coder = { dir: record.sessionDir, id: record.sessionId };
      for (const session of [scout, coder]) {
        const answer = await answeringThread(session);
        await answer("before the marker");
        expect(await answeredMessages(session)).toEqual(["before the marker", "before the marker"]);
        await answer("read");
        expect(await answeredMessages(session)).toEqual(["read", "read"]);

        const now = Date.now();
        markActivity(session.id, new Date(now));
        expect(await answeredMessages(session)).toEqual(["read", "read"]);
        await answer("unmarked");
        expect(await answeredMessages(session)).toEqual(["read", "read"]);
        markActivity(session.id, new Date(now + 1000));
        expect(await answeredMessages(session)).toEqual(["unmarked", "unmarked"]);

        await answer("of a killed runner");
        setSystemTime(new Date(Date.now() + MINUTE_MS));
        expect((await sessionSummary(session)).lastMessage).toBe("of a killed runner");
        setSystemTime();

        const answerInRetry = await answeringThread(session);
        await answerInRetry("of the new thread");
        expect(await answeredMessages(session)).toEqual(["of the new thread", "of the new thread"]);
        await answerInRetry("after the log grew");
        if (session !== coder) continue;
        appendFileSync(coderLog, `${JSON.stringify(stateEntry("running"))}\n`);
        expect(await answeredMessages(session)).toEqual(["after the log grew", "after the log grew"]);
      }
    } finally {
      setSystemTime();
      await closeEngine();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a thread session read at rest is kept beyond 60 s unless its task still runs",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml());
      const hourAgo = new Date(Date.now() - HOUR_MS);
      const cases: { id: string; state: State | null; answered: string }[] = [
        { id: ID_1, state: null, answered: "old" },
        { id: ID_2, state: "blocked", answered: "old" },
        { id: crypto.randomUUID(), state: "running", answered: "new" },
      ];
      for (const { id, state, answered } of cases) {
        const record = fakeRecord(id, caseDir);
        const session = { dir: record.sessionDir, id: record.sessionId };
        if (state !== null) utimesSync(writeSession(record, [TASK_ENTRY, stateEntry(state)]), hourAgo, hourAgo);
        const answer = await answeringThread(session);
        await answer("old");
        markActivity(session.id, hourAgo);
        await sessionSummary(session);
        await answer("new");
        setSystemTime(new Date(Date.now() + 2 * MINUTE_MS));
        expect([state, (await sessionSummary(session)).lastMessage]).toEqual([state, answered]);
        setSystemTime();
      }
    } finally {
      setSystemTime();
      await closeEngine();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a thread session read while the engine is unreachable is read again, a finished task's too",
  async () => {
    const pi = fakePiEngine(caseDir);
    const unreachableStateDir = join(caseDir, "not-a-state-dir");
    writeFileSync(unreachableStateDir, "");
    try {
      for (const [id, state] of [[ID_1, "running"], [ID_2, "done"]] as const) {
        writeFileSync(agentConfigPath(), pi.agentsYaml());
        const record = fakeRecord(id, caseDir);
        writeSession(record, [TASK_ENTRY, stateEntry(state)]);
        const session = { dir: record.sessionDir, id: record.sessionId };
        await (await answeringThread(session))("of the thread");
        markActivity(session.id, new Date());

        await closeEngine();
        writeFileSync(agentConfigPath(), Bun.YAML.stringify({ engine: { stateDir: unreachableStateDir } }));
        expect(await answeredMessages(session)).toEqual([null, "null"]);

        await closeEngine();
        writeFileSync(agentConfigPath(), pi.agentsYaml());
        expect(await answeredMessages(session)).toEqual(["of the thread", "of the thread"]);
      }
    } finally {
      await closeEngine();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

/**
 * A thread coder's timeline, read on while its conversation grows: each entry once, the factory's own messages left out
 * as on Pi.
 */
async function expectWholeConversationReadOn() {
  const record = fakeRecord("0f8fad5b-d9cb-469f-a165-70867728950e", caseDir);
  const session = { dir: record.sessionDir, id: record.sessionId };
  const log = writeSession(record, [TASK_ENTRY]);
  const append = (entry: object) => appendFileSync(log, `${JSON.stringify(entry)}\n`);
  const engine = (await connectEngine(() => {}))!;
  const agent = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
  const thread = (await engine.createSession({ agent, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace: caseDir })).id;
  await recordSessionThread(session, thread);
  const runTurn = async (text: string) => {
    await engine.awaitTurn(await engine.send(thread, { message: [{ type: "text", text }] }));
  };
  const conversation = (entries: TimelineEntry[]) =>
    entries.filter(({ kind }) => kind === "coder" || kind === "user").map(({ kind, data }) => [kind, (data as { text: string }).text]);

  const request = fakePiPrompt(reply("first answer"));
  await runTurn(request);
  const first = await taskTimeline(record, 0);
  expect(conversation(first.entries)).toEqual([["user", request], ["coder", "first answer"]]);

  // Logged late with an early time, as an entry written while the thread was read.
  append(stateEntry("running"));
  const feedback = fakePiPrompt(reply("second answer"));
  append({ type: "custom_message", customType: "factory-feedback", content: feedback, timestamp: new Date().toISOString() });
  await runTurn(feedback);
  const second = await taskTimeline(record, first.next);
  expect(second.entries.map(({ kind }) => kind)).toEqual(["state", "coder"]);
  expect(conversation(second.entries)).toEqual([["coder", "second answer"]]);

  expect(await taskTimeline(record, second.next)).toEqual({ entries: [], next: second.next });
  const whole = await taskTimeline(record, 0);
  expect(whole.next).toBe(second.next);
  expect(whole.entries).toHaveLength(first.entries.length + second.entries.length);
}

// One test for all: the engine's connection is kept per process.
test(
  "a thread coder's conversation is read once through its timeline, and it is silent since its thread's last entry, else its run's start",
  async () => {
    const pi = fakePiEngine(caseDir);
    const runnerEnd = join(caseDir, "runner-end");
    const runners: Bun.Subprocess[] = [];
    /** A running task with a live runner whose log of old entries was last written at `logWrittenAt`. */
    const runningTask = async (id: string, logWrittenAt: Date) => {
      const record = fakeRecord(id, caseDir);
      await writeTask(record);
      const log = writeSession(record, [TASK_ENTRY, stateEntry("running")]);
      utimesSync(log, logWrittenAt, logWrittenAt);
      runners.push(await runnerHolding(taskLockPath(id), record.sessionId, { ...process.env, FACTORY_FAKE_RUNNER_END: runnerEnd }));
      return { record, session: { dir: record.sessionDir, id: record.sessionId } };
    };
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml());
      const working = await runningTask(ID_1, new Date(Date.now() - HOUR_MS));
      const lastThreadEntryAt = await hangingThread(working.session);
      expect((await taskLook(working.record, null)).view.silentSince).toBe(lastThreadEntryAt);

      const nudge = { type: "custom", customType: "factory-message", timestamp: new Date().toISOString(), data: { text: "still there?" } };
      appendFileSync((await sessionFile(working.session))!, `${JSON.stringify(nudge)}\n`);
      const engine = (await connectEngine(() => {}))!;
      await engine.send((await sessionThread(working.session))!, { message: [{ type: "text", text: "still there?" }], delivery: "steer" });
      expect((await taskLook(working.record, null)).view.silentSince).toBe(lastThreadEntryAt);

      const withoutThreadEntries = await runningTask(ID_2, new Date());
      await recordSessionThread(withoutThreadEntries.session, "unknown-thread" as SessionId);
      expect((await taskLook(withoutThreadEntries.record, null)).view.silentSince).toBe(stateEntry("running").timestamp);

      await expectWholeConversationReadOn();
    } finally {
      writeFileSync(runnerEnd, "");
      await Promise.all(runners.map((runner) => runner.exited));
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);
