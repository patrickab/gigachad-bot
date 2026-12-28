/**
 * Notifications delivered by the extension, against a temp factory home: task records with an origin and session files
 * holding their state, a fake `pi` that notes `sendMessage`. No runner, no model.
 * A look runs its action in this process; one test keeps the CLI child (`useCliChild`), the way of the real extension.
 * A notifier a test starts itself follows a heard change after `DEBOUNCE_MS`; the extension's keep the production wait.
 */
import { afterAll, afterEach, describe, expect, setSystemTime, spyOn } from "bun:test";
import { once } from "node:events";
import { appendFileSync, existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { INJECTED_CONTEXT_TYPE } from "../../../harness-bridge/src/pi/piExtension.ts";
import type { InjectedContext, SessionId, SessionSummary, TurnId } from "harness-bridge";
import { assignAgentValues, caseDigits, caseSerial, caseTests, restoreEnv, until } from "../base/base-test-kit.ts";
import { runnerHolding, TASK_ENTRY } from "../task/core-test-kit.ts";
import { NOTICE_TYPE } from "./cards-tui.ts";
import factory from "./index.ts";
import { startNotifier } from "../actions/notifier.ts";
import type { AgentTable } from "../answers.ts";
import { sessionTree } from "../views/view-fixtures.ts";
import { agentTable, factoryTree, type TreeInput } from "../views/view-rows.ts";
import { callAction } from "../core.ts";
import { pendingMessages } from "../agents/message-client.ts";
import { deliveryRecordPath, ensureDeliveryRecord, readDeliveryRecord, toolServerPaths } from "../agents/tool-server.ts";
import { callInProcess, openTestPools, orchestratedWave, type FactoryCall } from "../actions/actions-test-kit.ts";
import { startEngineSessionDelivery, startMessageReactions, type MessageReactions } from "../actions/thread-supervisors.ts";
import { useKeptCliSpecs } from "./cli-test-kit.ts";
import * as cliCalls from "../actions/factory-call.ts";
import { taskLockPath, tasksDir, writeTask, type TaskRecord } from "../task/tasks.ts";
import { landHooksDir } from "../task/land-hook.ts";
import { markBrainstormSession, openBrainstorm } from "../plan/brainstorm.ts";
import { BLOCK_GROUP_WINDOW_MS } from "../notify/notify.ts";
import { lockFile } from "../base/lock.ts";
import { recordScoutState, scoutDir, scoutLockPath, writeScoutDeclaration } from "../agents/scouts.ts";
import { appendArchitectEvent } from "../plan/architect.ts";
import type { NewWaveEvent } from "../wave/wave-record.ts";
import { appendWaveEvent, createWave, noteToSupervisor, waveLockPath } from "../wave/wave-store.ts";
import { card } from "../base/card.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { ASSIGNMENT_ENV } from "../base/thread-record.ts";

const scratch = mkdtempSync(join(tmpdir(), "factory-notifier-test-"));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));
const stops: (() => void)[] = [];
/** Far below the production wait, so a test sees soon whether a change starts a look. */
const DEBOUNCE_MS = 50;
// These tests may run inside a factory task's own Pi (the runner sets it): each test sets it itself.
const savedEnv = { ...process.env };
afterAll(() => restoreEnv(savedEnv));

useKeptCliSpecs();

let useCliChild = () => {};
afterEach(() => useCliChild());

const test = caseTests(() => {
  const calls = spyOn(cliCalls, "factoryCall").mockImplementation(callInProcess);
  useCliChild = () => calls.mockRestore();
  delete process.env[ASSIGNMENT_ENV];
  process.env.PI_CODING_AGENT_DIR = join(scratch, `agent-${caseSerial()}`);
});
afterEach(() => {
  for (const stop of stops.splice(0)) stop();
  setSystemTime();
  delete process.env[ASSIGNMENT_ENV];
});

const ID = (n: number) => `00000000-0000-4000-8000-${caseDigits(caseSerial() * 10 + n)}`;

const sessionIdOf = (n: number) => `session-${caseSerial()}-${n}`;

/** A task of `origin` whose session holds the state `state`, `fields` over the record's. Answers the session file's path. */
async function taskOf(n: number, origin: string | null, state: string, fields: Partial<TaskRecord> = {}): Promise<string> {
  const sessionDir = join(process.env.PI_CODING_AGENT_DIR!, "factory", "sessions", "repo");
  const record: TaskRecord = {
    id: ID(n),
    repo: join(scratch, "repo"),
    branch: `task-${n}`,
    title: `task ${n}`,
    sessionId: sessionIdOf(n),
    sessionDir,
    createdAt: `2026-01-01T00:00:0${n}.000Z`,
    tag: "team/a",
    plan: null,
    wave: null,
    start: "",
    origin,
    ...fields,
  };
  mkdirSync(sessionDir, { recursive: true });
  const file = join(sessionDir, `2026-01-01T00-00-00-000Z_${record.sessionId}.jsonl`);
  writeFileSync(file, `${JSON.stringify(TASK_ENTRY)}\n${JSON.stringify({ type: "custom", customType: "factory-state", data: { state, round: 1, reason: "gates_failed" }, timestamp: "2026-01-01T00:01:00.000Z" })}\n`);
  await writeTask(record);
  return file;
}

/** What the writer of a task's state leaves (contract task-records), by its path. */
const signalTask = (n: number) => writeFileSync(join(tasksDir(), `${ID(n)}.changed`), "");

/**
 * The extension in a session `sessionId`; `branch` = the session's entries, `mode` Pi's. As in Pi a message is an entry
 * at once while the session is idle; `run` tells when a run is under way, whose `queue` a test empties itself.
 */
function piSession(sessionId: string, branch: { type: string; customType?: string; data?: unknown; details?: unknown; message?: unknown; timestamp?: string }[] = [], mode?: "tui" | "rpc") {
  const handlers = new Map<string, (event: unknown, ctx: unknown) => unknown>();
  const sent: { message: { customType: string; content: string; display?: boolean; details?: unknown }; options: unknown }[] = [];
  const entries: { customType: string; data: { text: string; brief: string } }[] = [];
  const run = { isActive: false, queue: [] as typeof branch };
  const pi = {
    registerCommand: () => undefined,
    registerMessageRenderer: () => undefined,
    registerEntryRenderer: () => undefined,
    registerShortcut: () => undefined,
    registerTool: () => undefined,
    on: (name: string, handler: (event: unknown, ctx: unknown) => unknown) => handlers.set(name, handler),
    appendEntry: (customType: string, data: { text: string; brief: string }) => entries.push({ customType, data }),
    sendUserMessage: () => undefined,
    sendMessage: (message: { customType: string; content: string; display?: boolean; details?: unknown }, options: unknown) => {
      sent.push({ message, options });
      (run.isActive ? run.queue : branch).push({ type: "custom_message", ...message });
    },
    setModel: async () => true,
  };
  const ctx = {
    cwd: scratch,
    mode,
    ui: { setStatus: () => undefined, notify: () => undefined, setWidget: () => undefined },
    sessionManager: { getSessionId: () => sessionId, getBranch: () => branch, getEntries: () => branch, getSessionFile: () => undefined },
    isIdle: () => !run.isActive,
  };
  factory(pi as unknown as ExtensionAPI);
  const emit = (name: string, event: object = {}) => handlers.get(name)?.(event, ctx);
  stops.push(() => void emit("session_shutdown"));
  return { sent, entries, emit, run };
}

/** `onError` of a notifier whose test judges its deliveries only: a retry of work the test holds is refused. */
const ignoreErrors = () => undefined;

/** The callback of a notifier whose session draws the waves widget, where the test judges no drawing. */
const drawNothing = () => undefined;

/** A notifier of `origin` started directly, drawing with `onWaves` when given; `sent` holds what it delivered, `peers` the keys of its peer notes. */
function notifierOf(origin: string, lastTurnAt: string | null = null, onWaves?: (input: TreeInput) => void) {
  const sent: string[] = [];
  const peers: string[] = [];
  const send = (text: string, notice: { key: string }) => void (notice.key.startsWith("peer:") ? peers : sent).push(text);
  const notifier = startNotifier({ origin, send, isTaskSession: () => false, onError: ignoreErrors, lastTurnAt, onWaves, debounceMs: DEBOUNCE_MS });
  stops.push(() => notifier.stop());
  return { sent, peers, look: () => notifier.look(), stop: () => notifier.stop() };
}

/** A listener where the tool server's socket is: a session that needs the server finds it running and starts none. */
async function runningToolServer(): Promise<void> {
  const { dir, socket } = toolServerPaths();
  mkdirSync(dir, { recursive: true });
  const server = createServer((connection) => connection.end()).listen(socket);
  stops.push(() => server.close());
  await once(server, "listening");
}

test("an engine session with open work names its process as the deliverer; the same session in a terminal takes that back", async () => {
  await runningToolServer();
  await taskOf(1, "sess-A", "blocked");
  const engineSession = piSession("sess-A", [], "rpc");
  await engineSession.emit("session_start");
  await until(() => existsSync(deliveryRecordPath("sess-A")));
  expect(await readDeliveryRecord("sess-A")).toMatchObject({ session: "sess-A", pid: process.pid });
  await engineSession.emit("session_shutdown");
  expect(existsSync(deliveryRecordPath("sess-A"))).toBe(true);

  await piSession("sess-A", [], "tui").emit("session_start");
  await until(() => !existsSync(deliveryRecordPath("sess-A")));
});

describe("pool messages", () => {
  const messageKeys = (session: ReturnType<typeof piSession>) => session.sent.flatMap(({ message }) => (message.details as { key: string }).key).filter((key) => key.startsWith("message:"));

  test("a Pi in a terminal gets each message once, also while the tool server looks for the same ones", async () => {
    let reactions: MessageReactions | undefined;
    const closePools = await openTestPools((message) => reactions?.arrived(message));
    const { supervisor, tellSupervisor } = await orchestratedWave(join(scratch, `repo-${caseSerial()}`), "sess-T");
    const terminal = piSession("sess-T", [], "tui");
    const injected: string[] = [];
    const engine = {
      getSession: async (id: SessionId) => ({ id }) as SessionSummary,
      injectContext: async (_id: SessionId, { key }: InjectedContext) => {
        injected.push(key!);
        return { into: "started" as const, turn: "turn" as TurnId };
      },
    };
    const errors: unknown[] = [];
    const onError = (error: unknown) => errors.push(error);
    reactions = startMessageReactions({ onError });
    const delivery = startEngineSessionDelivery({ engine, onError });
    try {
      await terminal.emit("session_start");
      const first = await tellSupervisor("to the terminal alone");
      await until(() => messageKeys(terminal).length === 1);
      expect(messageKeys(terminal)).toEqual([`message:${first.id}`]);
      expect(terminal.sent.at(-1)!.options).toEqual({ triggerTurn: true });

      // As if the tool server took the session for a closed one: both now look at every message.
      await ensureDeliveryRecord("sess-T");
      const stored: string[] = [`message:${first.id}`];
      for (const n of [1, 2, 3, 4]) {
        stored.push(`message:${(await tellSupervisor(`message ${n}`)).id}`);
        await ensureDeliveryRecord("sess-T");
        await until(() => messageKeys(terminal).length + injected.length >= stored.length);
      }
      await until(async () => (await pendingMessages(supervisor)).length === 0);
      expect([...messageKeys(terminal), ...injected].toSorted()).toEqual(stored.toSorted());
      expect(errors).toEqual([]);
    } finally {
      await terminal.emit("session_shutdown");
      await Promise.all([reactions.stop(), delivery.stop()]);
      await closePools();
    }
  });

  test("a message queued for a running agent is delivered only once the session holds it: after an interrupt it is given again, other notices go on", async () => {
    let reactions: MessageReactions | undefined;
    const closePools = await openTestPools((message) => reactions?.arrived(message));
    const { supervisor, tellSupervisor } = await orchestratedWave(join(scratch, `repo-${caseSerial()}`), "sess-T");
    const waitingTexts = async () => (await pendingMessages(supervisor)).map(({ message }) => message.text);
    const terminal = piSession("sess-T", [], "tui");
    reactions = startMessageReactions({ onError: ignoreErrors });
    try {
      terminal.run.isActive = true;
      await terminal.emit("session_start");
      const { id } = await tellSupervisor("queued");
      await until(() => messageKeys(terminal).length === 1);
      // Heard by the folder of tasks only once a look found own work, which the next call's end tells of.
      await taskOf(1, "sess-T", "blocked");
      cliCalls.announceFactoryCallEnd("sess-T");
      await until(() => terminal.sent.some(({ message }) => (message.details as { key: string }).key.startsWith("task:")));
      expect([messageKeys(terminal), await waitingTexts()]).toEqual([[`message:${id}`], ["queued"]]);

      // The user's interrupt: Pi clears the queue, then the run settles.
      terminal.run.queue.length = 0;
      terminal.run.isActive = false;
      await terminal.emit("agent_settled", { aborted: true });
      await until(async () => (await waitingTexts()).length === 0);
      expect(messageKeys(terminal)).toEqual([`message:${id}`, `message:${id}`]);
      expect(terminal.sent.at(-1)!.options).toEqual({ triggerTurn: false });
    } finally {
      await terminal.emit("session_shutdown");
      await reactions.stop();
      await closePools();
    }
  });

  test("a terminal with a queued message gets no delivery record, also not for a second message that comes meanwhile", async () => {
    let reactions: MessageReactions | undefined;
    const closePools = await openTestPools((message) => reactions?.arrived(message));
    const { tellSupervisor } = await orchestratedWave(join(scratch, `repo-${caseSerial()}`), "sess-T");
    await tellSupervisor("queued");
    const terminal = piSession("sess-T", [], "tui");
    const graceMs = 50;
    try {
      terminal.run.isActive = true;
      await terminal.emit("session_start");
      await until(() => messageKeys(terminal).length === 1);
      reactions = startMessageReactions({ onError: ignoreErrors, graceMs });
      await Bun.sleep(4 * graceMs);
      expect(existsSync(deliveryRecordPath("sess-T"))).toBe(false);
      await tellSupervisor("second");
      await Bun.sleep(4 * graceMs);
      await reactions.stop();
      expect([existsSync(deliveryRecordPath("sess-T")), messageKeys(terminal).length]).toEqual([false, 1]);
    } finally {
      await terminal.emit("session_shutdown");
      await reactions?.stop();
      await closePools();
    }
  });

  test("messages a run that ended by itself did not take are given again, the last one starting the turn", async () => {
    const closePools = await openTestPools();
    const { supervisor, tellSupervisor } = await orchestratedWave(join(scratch, `repo-${caseSerial()}`), "sess-T");
    const ids = [(await tellSupervisor("one")).id, (await tellSupervisor("two")).id];
    const terminal = piSession("sess-T", [], "tui");
    try {
      terminal.run.isActive = true;
      await terminal.emit("session_start");
      await until(() => messageKeys(terminal).length === 2);
      const givenBefore = terminal.sent.length;
      terminal.run.queue.length = 0;
      terminal.run.isActive = false;
      await terminal.emit("agent_settled", { aborted: false });

      const givenAgain = terminal.sent.slice(givenBefore).map(({ message, options }) => [(message.details as { key: string }).key, options]);
      expect(givenAgain).toEqual([
        [`message:${ids[0]}`, { triggerTurn: false }],
        [`message:${ids[1]}`, { triggerTurn: true }],
      ]);
      await until(async () => (await pendingMessages(supervisor)).length === 0);
    } finally {
      await terminal.emit("session_shutdown");
      await closePools();
    }
  });

  test("the copy of a held message left in the queue becomes a note; a first copy, a notice and an injected context stay", async () => {
    const heldEntry = { type: "custom_message", customType: NOTICE_TYPE, details: { key: "message:held" } };
    const terminal = piSession("sess-T", [heldEntry, { ...heldEntry, details: { key: "task:told" } }]);
    const contentAfter = async (customType: string, key: string) => {
      const message = { role: "custom", customType, content: "the text", details: { key } };
      const replaced = (await terminal.emit("message_end", { message })) as { message: { content: string } } | undefined;
      return replaced?.message.content ?? message.content;
    };
    expect(await contentAfter(NOTICE_TYPE, "message:held")).not.toContain("the text");
    const untouched = [await contentAfter(NOTICE_TYPE, "message:new"), await contentAfter(NOTICE_TYPE, "task:told"), await contentAfter(INJECTED_CONTEXT_TYPE, "message:held")];
    expect(untouched).toEqual(["the text", "the text", "the text"]);
  });

  test("a message still queued when its session ends goes to the next one", async () => {
    const closePools = await openTestPools();
    const { tellSupervisor } = await orchestratedWave(join(scratch, `repo-${caseSerial()}`), "sess-T");
    const { id } = await tellSupervisor("queued");
    const ending = piSession("sess-T", [], "tui");
    const resumed = piSession("sess-T", [], "tui");
    try {
      ending.run.isActive = true;
      await ending.emit("session_start");
      await until(() => messageKeys(ending).length === 1);
      await ending.emit("session_shutdown");
      await resumed.emit("session_start");
      await until(() => messageKeys(resumed).length === 1);
      expect(messageKeys(resumed)).toEqual([`message:${id}`]);
    } finally {
      await resumed.emit("session_shutdown");
      await closePools();
    }
  });

  for (const customType of [NOTICE_TYPE, INJECTED_CONTEXT_TYPE]) {
    test(`a message the terminal's conversation holds already as ${customType} is only confirmed`, async () => {
      const closePools = await openTestPools();
      const { supervisor, tellSupervisor } = await orchestratedWave(join(scratch, `repo-${caseSerial()}`), "sess-T");
      const { id } = await tellSupervisor("added before Pi died");
      const held = { type: "custom_message", customType, details: { key: `message:${id}` } };
      const terminal = piSession("sess-T", [held], "tui");
      try {
        await terminal.emit("session_start");
        await until(async () => (await pendingMessages(supervisor)).length === 0);
        expect(messageKeys(terminal)).toEqual([]);
      } finally {
        await terminal.emit("session_shutdown");
        await closePools();
      }
    });
  }
});

/** A wave of `origin` on the test repository, targeting `main`, with `events` in its log. */
async function waveOf(n: number, origin: string, events: NewWaveEvent[] = []): Promise<void> {
  const declaration = { id: ID(n), repo: join(scratch, "repo"), tag: `team/w${n}`, plan: null, title: `wave ${n}`, request: "", branch: `wave-${n}`, target: "main", base: "0".repeat(40), contracts: ["api"], origin, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} };
  await createWave(declaration);
  for (const event of events) await appendWaveEvent(ID(n), event);
}

/** A scout session `origin` started; `report` makes it done with that report. Answers its directory. */
async function scoutOf(n: number, origin: string, report?: string): Promise<string> {
  const caller = { kind: "session" as const, id: origin };
  const dir = scoutDir(caller, ID(n));
  // Held by this process, as by a live runner: the scout is not interrupted.
  await lockFile(scoutLockPath(dir), "held by the test");
  await writeScoutDeclaration(dir, { id: ID(n), role: "scout", answerContract: null, caller, repo: join(scratch, "repo"), cwd: scratch, concern: "how a works", params: { writes: ["map/a/b"] }, mapStore: "app", plan: null, commit: "abc", agent: { tier: "small", model: "test/scout", thinking: null }, createdAt: "2026-01-01T00:00:00.000Z" });
  await recordScoutState(dir, "running");
  if (report !== undefined) await scoutDone(dir, report);
  return dir;
}

async function scoutDone(dir: string, report: string): Promise<void> {
  writeFileSync(join(dir, "report.md"), report);
  await recordScoutState(dir, "done");
}

/** A proof of `origin` whose runner holds no lock, `lines` after its declaration. */
function proofOf(n: number, origin: string, lines: Record<string, unknown>[] = []): string {
  const dir = join(process.env.PI_CODING_AGENT_DIR!, "factory", "proofs");
  mkdirSync(dir, { recursive: true });
  const declaration = { repo: join(scratch, "repo"), branch: "main", commit: "0".repeat(40), origin };
  const added = { seq: 1, at: "2026-01-01T00:00:00.000Z", by: "factory", op: "add", id: "proof-1", data: declaration };
  const events = lines.map(({ at, ...data }, index) => ({ seq: index + 2, at, by: "factory", op: "event", data }));
  const file = join(dir, `${ID(n)}.jsonl`);
  writeFileSync(file, [added, ...events].map((line) => `${JSON.stringify(line)}\n`).join(""));
  return file;
}

describe("scout reports to the session that started them", () => {
  test("a report arrives once as a factory report with its text; another session's scout is left alone", async () => {
    const dir = await scoutOf(1, "sess-A");
    await scoutOf(2, "sess-B", "B's report");
    const a = notifierOf("sess-A");
    await a.look();
    expect(a.sent).toEqual([]);
    // Heard through the watch of the scout's directory: no look of the test's.
    await scoutDone(dir, "MISSING\n1. nothing");
    await until(() => a.sent.length > 0);
    expect(a.sent[0]).toContain("MISSING\n1. nothing");
    const again = notifierOf("sess-A");
    await again.look();
    expect([a.sent.length, again.sent]).toEqual([1, []]);
  });
});

describe("what starts a look", () => {
  /** After it no look follows a change: far above `DEBOUNCE_MS`, as a loaded machine hears changes late. */
  const SETTLE_MS = 400;

  /** A notifier of sess-A at rest whose looks are counted; `duringLook` runs once, inside the next look, after its read. */
  async function countedNotifier() {
    const looks = { count: 0, duringLook: undefined as (() => void) | undefined };
    spyOn(cliCalls, "factoryCall").mockImplementation((async (action, params, options) => {
      const answer = await callInProcess(action, params, options);
      if (action !== "notices.pending") return answer;
      looks.count++;
      looks.duringLook?.();
      looks.duringLook = undefined;
      return answer;
    }) as FactoryCall);
    // Drawing: only then does an edit of the brainstorm start a look.
    const notifier = notifierOf("sess-A", null, drawNothing);
    await notifier.look();
    // What the case's own setup changed is heard and looked at before the count starts.
    await Bun.sleep(SETTLE_MS);
    await notifier.look();
    looks.count = 0;
    return { looks, notifier };
  }

  /** A task at work: a stand-in for its runner holds its lock until the test ends. */
  async function workingTask(n: number, origin: string): Promise<string> {
    const file = await taskOf(n, origin, "running");
    const runner = await runnerHolding(taskLockPath(ID(n)), sessionIdOf(n), { ...process.env, FAKE_RUNNER_END: join(scratch, "runner-end") });
    stops.push(() => runner.kill("SIGKILL"));
    return file;
  }

  // Each prepares its records and answers what makes the news.
  const news: [string, () => Promise<() => unknown>][] = [
    [
      "a task's marker",
      async () => {
        await workingTask(1, "sess-A");
        return () => signalTask(1);
      },
    ],
    [
      "a task's lock removed, as by a runner of an older release",
      async () => {
        await workingTask(1, "sess-A");
        return () => rmSync(taskLockPath(ID(1)));
      },
    ],
    [
      "a wave's event",
      async () => {
        await waveOf(1, "sess-A");
        await lockFile(waveLockPath(ID(1)), "held by the test");
        return () => appendWaveEvent(ID(1), { kind: "stage", stage: "building", reason: null });
      },
    ],
    [
      "a proof's end",
      async () => {
        const file = proofOf(1, "sess-A");
        return () => appendFileSync(file, `${JSON.stringify({ seq: 2, at: "2026-01-01T00:01:00.000Z", by: "factory", op: "event", data: { state: "passed", steps: [] } })}\n`);
      },
    ],
    [
      "a scout's report",
      async () => {
        const dir = await scoutOf(1, "sess-A");
        return () => scoutDone(dir, "the report");
      },
    ],
    [
      "a landing hook's exit code",
      async () => {
        await workingTask(1, "sess-A");
        return () => writeFileSync(join(landHooksDir(), "hook.exit"), "0");
      },
    ],
    [
      "an architect turn's end",
      async () => {
        const store = `app/plan-${caseSerial()}`;
        await appendArchitectEvent(store, { kind: "turn", id: ID(9), origin: "sess-A" });
        return () => appendArchitectEvent(store, { kind: "end", id: ID(9), state: "failed", error: "no slot" });
      },
    ],
    [
      "a brainstorm record",
      async () => {
        process.env.MEMORY_STORE_ROOT = join(scratch, `stores-${caseSerial()}`);
        const repo = join(scratch, "repo");
        await markBrainstormSession("sess-A", repo);
        const brainstorm = await openBrainstorm(repo);
        return () => brainstorm.logs.plan.add({ plan_name: "p", approved: "no" }, "user");
      },
    ],
  ];
  for (const [name, prepare] of news) {
    test(`${name} does`, async () => {
      const makeNews = await prepare();
      const { looks } = await countedNotifier();
      await makeNews();
      await until(() => looks.count > 0);
    });
  }

  test("an append to a task's session file and the marker of another session's task do not", async () => {
    const file = await workingTask(1, "sess-A");
    await workingTask(2, "sess-B");
    const { looks } = await countedNotifier();
    appendFileSync(file, `${JSON.stringify({ type: "message", message: { role: "assistant", content: [] } })}\n`);
    signalTask(2);
    await Bun.sleep(SETTLE_MS);
    expect(looks.count).toBe(0);
  });

  describe("in a session without own work", () => {
    /** Another session's task and wave, held by this process as by live runners; answers what changes both. */
    async function othersWork(): Promise<() => Promise<void>> {
      await taskOf(1, "sess-B", "running");
      await waveOf(2, "sess-B");
      await lockFile(taskLockPath(ID(1)), "held by the test");
      await lockFile(waveLockPath(ID(2)), "held by the test");
      return async () => {
        rmSync(taskLockPath(ID(1)));
        await appendWaveEvent(ID(2), { kind: "stage", stage: "building", reason: null });
      };
    }
    const factoryToolCall = (origin: string) => cliCalls.callFactoryToolChild({ params: { action: "tasks.list" }, role: "supervisor", cwd: scratch, origin });

    test("another session's task and wave do not, the slow look does", async () => {
      const intervals = spyOn(globalThis, "setInterval");
      const changeOthersWork = await othersWork();
      const { looks } = await countedNotifier();
      const slowLook = intervals.mock.calls.find(([, delay]) => delay === 60_000)?.[0] as () => void;
      intervals.mockRestore();
      await changeOthersWork();
      await Bun.sleep(SETTLE_MS);
      expect(looks.count).toBe(0);
      slowLook();
      await until(() => looks.count > 0);
    });

    test("a factory call of its own does once, another session's and one after stop() do not", async () => {
      const { looks, notifier } = await countedNotifier();
      await factoryToolCall("sess-B");
      await Bun.sleep(SETTLE_MS);
      expect(looks.count).toBe(0);
      await factoryToolCall("sess-A");
      await until(() => looks.count > 0);
      await Bun.sleep(SETTLE_MS);
      expect(looks.count).toBe(1);
      await notifier.stop();
      await factoryToolCall("sess-A");
      await Bun.sleep(SETTLE_MS);
      expect(looks.count).toBe(1);
    });

    test("a change in a shared folder does once a look found own work", async () => {
      const changeOthersWork = await othersWork();
      const { looks, notifier } = await countedNotifier();
      await workingTask(3, "sess-A");
      await notifier.look();
      await Bun.sleep(SETTLE_MS);
      looks.count = 0;
      await changeOthersWork();
      await until(() => looks.count > 0);
    });
  });

  test("a signal written while a look runs leads to another look", async () => {
    await workingTask(1, "sess-A");
    const { looks, notifier } = await countedNotifier();
    looks.duringLook = () => signalTask(1);
    await notifier.look();
    await until(() => looks.count === 2);
  });

  test("the end of a held block's window does, though no file changes", async () => {
    await workingTask(1, "sess-A");
    const blockedFile = await taskOf(2, "sess-A", "running");
    const windowEnd = Date.now() + 3_000;
    const at = new Date(windowEnd - BLOCK_GROUP_WINDOW_MS).toISOString();
    const entries = [
      { type: "custom", customType: "factory-merge", timestamp: at, data: { ok: false, commit: null, error: "the target is gone", depsSynced: false } },
      { type: "custom", customType: "factory-state", timestamp: at, data: { state: "blocked", round: 1, reason: "merge_failed" } },
    ];
    appendFileSync(blockedFile, entries.map((entry) => `${JSON.stringify(entry)}\n`).join(""));
    const { sent, look } = notifierOf("sess-A");
    await look();
    expect(sent).toEqual([]);
    await until(() => sent.length > 0);
    expect(Date.now()).toBeGreaterThanOrEqual(windowEnd);
  });
});

describe("the widget's input", () => {
  test("holds every wave's look (a merged one as read again after a write) and its plans' agents", async () => {
    process.env.MEMORY_STORE_ROOT = join(scratch, `stores-${caseSerial()}`);
    const store = `app/plan-${caseSerial()}`;
    await appendArchitectEvent(store, { kind: "turn", id: ID(9), origin: "sess-A" });
    await appendArchitectEvent(store, { kind: "end", id: ID(9), state: "done", decisions: [], specifications: [] });
    await waveOf(1, "sess-A", [{ kind: "stage", stage: "merged", reason: null }]);
    await createWave({ id: ID(2), repo: join(scratch, "repo"), tag: "p/open", plan: store, title: "open", request: "", branch: "wave-2", target: "main", base: "0".repeat(40), contracts: [], origin: "sess-A", createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    const inputs: TreeInput[] = [];
    const notifier = startNotifier({ origin: "sess-A", send: () => {}, isTaskSession: () => false, onError: ignoreErrors, lastTurnAt: null, onWaves: (input) => inputs.push(input) });
    stops.push(() => notifier.stop());
    await notifier.look();
    // A write after the wave became final: it is read again, and shows it cancelled.
    await appendWaveEvent(ID(1), { kind: "stage", stage: "cancelled", reason: null });
    await notifier.look();
    const last = inputs.at(-1)!;
    const waves = Object.fromEntries(last.waves.map((wave) => [wave.view.id, wave]));
    expect(waves[ID(1)]).toMatchObject({ view: { stage: "cancelled" }, ended: expect.any(String) });
    expect(waves[ID(2)]).toMatchObject({ ended: null, agents: [] });
    expect(waves[ID(2)].began).toBe(waves[ID(2)].view.createdAt);
    expect(last.plans.map((plan) => plan.plan)).toEqual([store]);
  });

  test("builds the same tree as a fresh read and the same agents as waves.list {origin}, a cached final look included; a wave ended before the window comes as its fold", async () => {
    process.env.MEMORY_STORE_ROOT = join(scratch, `stores-${caseSerial()}`);
    const store = `app/plan-${caseSerial()}`;
    const day = 24 * 3_600_000;
    const now = Date.now();
    await waveOf(1, "sess-A", [{ at: new Date(now - 2 * day).toISOString(), kind: "stage", stage: "merged", reason: null }]);
    await waveOf(2, "sess-A", [{ kind: "stage", stage: "merged", reason: null }]);
    // Final from the start: an open wave's time runs on between the child's look and the listing.
    await createWave({ id: ID(3), repo: join(scratch, "repo"), tag: "p/open", plan: store, title: "open", request: "", branch: "wave-3", target: "main", base: "0".repeat(40), contracts: [], origin: "sess-A", createdAt: new Date(now).toISOString(), overrides: {} });
    await appendWaveEvent(ID(3), { kind: "stage", stage: "merged", reason: null });
    await appendArchitectEvent(store, { kind: "turn", id: ID(9), origin: "sess-A" });
    await taskOf(4, "sess-A", "done");
    const inputs: TreeInput[] = [];
    const notifier = startNotifier({ origin: "sess-A", send: () => {}, isTaskSession: () => false, onError: ignoreErrors, lastTurnAt: null, onWaves: (input) => inputs.push(input) });
    stops.push(() => notifier.stop());
    const expectSameAsListing = async () => {
      await notifier.look();
      const input = inputs.at(-1)!;
      const at = new Date().toISOString();
      const listing = (await callAction("waves.list", { origin: "sess-A" })) as { agents: AgentTable };
      expect({ tree: factoryTree(input, at), agents: agentTable(input, at) }).toEqual({ tree: await sessionTree("sess-A"), agents: listing.agents });
      return { looks: input.waves.map((wave) => wave.view.id).toSorted(), folds: input.ended.map((fold) => fold.id) };
    };
    expect(await expectSameAsListing()).toEqual({ looks: [ID(2), ID(3)], folds: [ID(1)] });
    // A look first read is read once more; from then on the kept looks stand in for fresh ones.
    expect(await expectSameAsListing()).toEqual({ looks: [ID(2), ID(3)], folds: [ID(1)] });
    expect(await expectSameAsListing()).toEqual({ looks: [ID(2), ID(3)], folds: [ID(1)] });
  });
});

describe("a final, delivered wave", () => {
  /** Two merged waves and three looks of a notifier: what each look asked and answered of the tree and the skipped waves. */
  async function threeLooks(onWaves?: (input: TreeInput) => void) {
    for (const n of [1, 2]) await waveOf(n, "sess-A", [{ kind: "stage", stage: "merged", reason: null }]);
    const looks: { hasTree: boolean; skipped: string[] }[] = [];
    spyOn(cliCalls, "factoryCall").mockImplementation((async (action, params, options) => {
      const answer = await callInProcess(action, params, options);
      if (action !== "notices.pending") return answer;
      const { skip } = params as { skip: { waves: string[] } };
      looks.push({ hasTree: (answer as { tree: TreeInput | null }).tree !== null, skipped: skip.waves });
      return answer;
    }) as FactoryCall);
    const { look } = notifierOf("sess-A", null, onWaves);
    for (let lookCount = 0; lookCount < 3; lookCount++) await look();
    return looks;
  }

  test("is read no more by a notifier that draws nothing, which asks for no tree", async () => {
    const looks = await threeLooks();
    expect(looks.some((look) => look.hasTree)).toBe(false);
    expect([looks[0].skipped, looks.at(-1)!.skipped]).toEqual([[], [ID(1), ID(2)]]);
  });

  test("is drawn on every look of a notifier that draws, also once it is read no more", async () => {
    const drawn: string[][] = [];
    const looks = await threeLooks((input) => drawn.push(input.waves.map((wave) => wave.view.id)));
    expect(looks.at(-1)!.skipped).toEqual([ID(1), ID(2)]);
    expect(looks.every((look) => look.hasTree)).toBe(true);
    expect(drawn).toEqual(looks.map(() => [ID(1), ID(2)]));
  });
});

describe("the extension delivers notices", () => {
  test("on start: the notice of its own task, as a message that starts a turn; another session's is left alone", async () => {
    useCliChild();
    await taskOf(1, "sess-A", "blocked");
    await taskOf(2, "sess-B", "blocked");
    const a = piSession("sess-A");
    await a.emit("session_start");
    await until(() => a.sent.length > 0);
    expect(a.sent).toHaveLength(1);
    expect(a.sent[0].options).toEqual({ triggerTurn: true });
    expect(a.sent[0].message.content).toContain(ID(1).slice(0, 8));
    const b = piSession("sess-B");
    await b.emit("session_start");
    await until(() => b.sent.length > 0);
    expect(b.sent[0].message.content).toContain(`task ${ID(2).slice(0, 8)}`);
  });

  test("the model gets a notice's brief in a hidden message; its whole text is a transcript entry", async () => {
    await taskOf(1, "sess-A", "blocked");
    const a = piSession("sess-A");
    await a.emit("session_start");
    await until(() => a.sent.length > 0);
    const [entry] = a.entries;
    expect(a.sent[0].message).toMatchObject({ customType: "factory-notice", content: entry.data.brief, display: false });
    // The task's title row is the whole text's, not the brief's.
    expect([entry.customType, entry.data.text.includes("task 1\n"), entry.data.brief.includes("task 1\n")]).toEqual(["factory-notice", true, false]);
  });

  test("when a record changes", async () => {
    const file = await taskOf(1, "sess-A", "done");
    const a = notifierOf("sess-A");
    await a.look();
    expect(a.sent).toEqual([]);
    appendFileSync(file, `${JSON.stringify({ type: "custom", customType: "factory-question", data: { text: "Which branch?" } })}\n`);
    appendFileSync(file, `${JSON.stringify({ type: "custom", customType: "factory-state", data: { state: "waiting_answer", round: 1, reason: "asked" }, timestamp: "2026-01-01T00:02:00.000Z" })}\n`);
    signalTask(1);
    // Heard through the watch of the tasks dir: no look of the test's.
    await until(() => a.sent.length > 0);
    expect(a.sent).toHaveLength(1);
  });

  test("a task's own session delivers nothing: a runner's Pi, or a session holding a factory-task entry", async () => {
    await taskOf(1, "sess-A", "blocked");
    const unassign = assignAgentValues({ [AGENT_VALUE.taskSession]: "1" });
    const runner = piSession("sess-A");
    await runner.emit("session_start");
    unassign();
    const own = piSession("sess-A", [{ type: "custom", customType: "factory-task", data: {} }]);
    await own.emit("session_start");
    // Its notice is still unclaimed: a session of the same origin that is no task's gets it.
    const probe = notifierOf("sess-A");
    await probe.look();
    expect([runner.sent, own.sent, probe.sent.length]).toEqual([[], [], 1]);
  });
});

describe("interrupted work", () => {
  test("a task found interrupted is retried once; it is reported meanwhile and after", async () => {
    await taskOf(1, "sess-A", "running");
    const errors: unknown[] = [];
    const notifier = startNotifier({ origin: "sess-A", send: () => undefined, isTaskSession: () => false, lastTurnAt: null, onError: (error) => errors.push(error) });
    stops.push(() => notifier.stop());
    await notifier.look();
    await notifier.look();
    // No `pi` to start: the one retry fails, and is not repeated.
    expect(errors).toHaveLength(1);
  });

  test("a wave found interrupted is retried exactly once, across looks and a restart, and its interrupted task with it", async () => {
    await waveOf(1, "sess-A", [{ kind: "stage", stage: "building", reason: null }]);
    await taskOf(2, "sess-A", "running", { wave: ID(1) });
    const retried: { action: string; params: unknown }[] = [];
    // The retry itself would start a runner: it is only noted, so the wave stays interrupted for the later looks.
    const callWithoutRetry = (async (action, params, options) => {
      if (!action.endsWith(".retry")) return callInProcess(action, params, options);
      retried.push({ action, params });
      // A second retry would be followed by endless ones: the notifiers stop, so the test fails instead of hanging.
      if (retried.length > 1) for (const stop of stops) stop();
      return {};
    }) as FactoryCall;
    spyOn(cliCalls, "factoryCall").mockImplementation(callWithoutRetry);
    const session = notifierOf("sess-A");
    await session.look();
    await session.look();
    const restarted = notifierOf("sess-A");
    await restarted.look();

    expect(retried).toEqual([{ action: "waves.retry", params: { id: ID(1) } }]);
  });
});

describe("gate proofs", () => {
  test("an interrupted proof that later ends is reported again with its result; another origin's proof is not reported", async () => {
    const own = proofOf(1, "sess-A");
    proofOf(2, "sess-B");
    const { sent, look } = notifierOf("sess-A");
    await look();
    expect(sent).toHaveLength(1);
    expect(sent[0]).toContain("interrupted");
    appendFileSync(own, `${JSON.stringify({ seq: 2, at: "2026-01-01T00:01:00.000Z", by: "factory", op: "event", data: { state: "passed", steps: [] } })}\n`);
    await look();
    expect(sent).toHaveLength(2);
    // Delivered once.
    await look();
    expect(sent).toHaveLength(2);
  });
});

describe("a notice that needs an answer", () => {
  test("is sent once per key: not on a timer, not after a restart; a new state of its task is sent once", async () => {
    let now = Date.parse("2026-02-01T00:00:00.000Z");
    setSystemTime(now);
    const file = await taskOf(1, "sess-A", "waiting_answer");
    const a = notifierOf("sess-A");
    await a.look();
    for (const hours of [1, 3, 24]) {
      now += hours * 3_600_000;
      setSystemTime(now);
      await a.look();
    }
    const restarted = notifierOf("sess-A");
    await restarted.look();
    expect([a.sent.length, restarted.sent.length]).toEqual([1, 0]);
    appendFileSync(file, `${JSON.stringify({ type: "custom", customType: "factory-state", data: { state: "waiting_answer", round: 2, reason: "gates_failed" }, timestamp: "2026-01-01T00:02:00.000Z" })}\n`);
    await restarted.look();
    await a.look();
    await restarted.look();
    expect(a.sent.length + restarted.sent.length).toBe(2);
  });

  test("the notices of one look start one turn, with its last message, only when one needs an answer", async () => {
    for (const [origin, needsAnswer, n] of [["sess-A", true, 1], ["sess-B", false, 4]] as const) {
      await scoutOf(n, origin, "a report");
      proofOf(n + 1, origin, [{ state: "passed", at: "2026-01-01T00:01:00.000Z", steps: [] }]);
      if (needsAnswer) await taskOf(n + 2, origin, "blocked");
      const session = piSession(origin);
      await session.emit("session_start");
      await until(() => session.sent.length === (needsAnswer ? 3 : 2));
      expect(session.sent.map((sent) => (sent.options as { triggerTurn: boolean }).triggerTurn)).toEqual(needsAnswer ? [false, false, true] : [false, false]);
    }
  });
});

describe("peer notes: what other sessions' work did on the repository", () => {
  const LATER = "2026-01-02T00:00:00.000Z";
  // sess-A causes each event; sess-B has open work on the same repository and target.
  const causes: [string, () => Promise<unknown>][] = [
    ["a wave merged into the target", () => waveOf(5, "sess-A", [{ kind: "merge", at: LATER, from: "a", to: "b", files: 2, config: true }])],
    [
      "a task merged into the target",
      async () => {
        const file = await taskOf(5, "sess-A", "done");
        appendFileSync(file, `${JSON.stringify({ type: "custom", customType: "factory-merge", data: { ok: true, commit: "c".repeat(40), error: null, depsSynced: false, files: 1, config: false } })}\n`);
      },
    ],
    [
      "a contract the waves list changed",
      async () => {
        for (const [n, origin] of [[5, "sess-A"], [6, "sess-B"]] as const) await waveOf(n, origin, [{ kind: "contract", name: "api", paths: ["run/contract/api.md"], changes: [], done: [], by: "sess-A" }]);
      },
    ],
    ["another session's wave blocked by infra", () => waveOf(5, "sess-A", [{ kind: "stage", stage: "blocked", reason: "infra", detail: "the merge worktree: gone" }])],
  ];
  for (const [name, cause] of causes) {
    test(`${name}: the causing session gets none, the other one once`, async () => {
      await taskOf(1, "sess-A", "running");
      await taskOf(2, "sess-B", "running");
      // Held by this process, as by live runners: the open tasks are not interrupted, so no look retries them.
      for (const n of [1, 2]) await lockFile(taskLockPath(ID(n)), "held by the test");
      const [a, b] = [notifierOf("sess-A"), notifierOf("sess-B")];
      const lookBoth = async () => {
        await a.look();
        await b.look();
        return [a.peers.length, b.peers.length];
      };
      await lookBoth();
      await cause();
      expect([await lookBoth(), await lookBoth()]).toEqual([
        [0, 1],
        [0, 1],
      ]);
    });
  }
});

describe("informing notices of states before the session's last turn", () => {
  const LAST_TURN = "2999-01-01T00:00:00.000Z";
  const MERGED: NewWaveEvent = { kind: "stage", stage: "merged", reason: null };

  /** Waves 1 and 2 merged without a plan (wave 3 building keeps their milestone open), wave 4 merged in a plan, task 5 blocked. */
  async function informedWork(origin: string): Promise<void> {
    process.env.MEMORY_STORE_ROOT = join(scratch, `stores-${caseSerial()}`);
    for (const n of [1, 2]) await waveOf(n, origin, [MERGED]);
    await waveOf(3, origin);
    // Held by this process, as by a live runner: the open wave is not interrupted.
    await lockFile(waveLockPath(ID(3)), "held by the test");
    await createWave({ id: ID(4), repo: join(scratch, "repo"), tag: "p/w4", plan: `app/plan-${caseSerial()}`, title: "wave 4", request: "", branch: "wave-4", target: "main", base: "0".repeat(40), contracts: [], origin, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    await appendWaveEvent(ID(4), MERGED);
    await taskOf(5, origin, "blocked");
  }

  test("arrive as one quiet line per plan, not again after a restart; one that needs an answer arrives complete", async () => {
    await informedWork("sess-A");
    const session = piSession("sess-A", [{ type: "message", message: { role: "assistant" }, timestamp: LAST_TURN }]);
    await session.emit("session_start");
    await until(() => session.sent.length === 3);
    const lines = session.sent.map(({ message, options }) => ({ key: (message.details as { key: string }).key, text: message.content, triggersTurn: (options as { triggerTurn: boolean }).triggerTurn }));
    const [planless, plan, task] = lines;
    expect([planless.text.includes("team/w1"), planless.text.includes("team/w2"), planless.triggersTurn]).toEqual([true, true, false]);
    expect([plan.text.includes("p/w4"), plan.text.includes("team/w1"), plan.triggersTurn]).toEqual([true, false, false]);
    expect([task.key.startsWith(`task:${ID(5)}`), task.triggersTurn]).toEqual([true, true]);
    const restarted = notifierOf("sess-A", LAST_TURN);
    await restarted.look();
    expect(restarted.sent).toEqual([]);
  });

  for (const [name, lastTurnAt] of [["a state newer than the last turn", "2000-01-01T00:00:00.000Z"], ["a session without a last turn", null]] as const) {
    test(`${name} arrives one by one`, async () => {
      await informedWork("sess-A");
      const session = notifierOf("sess-A", lastTurnAt);
      await session.look();
      expect(session.sent).toHaveLength(4);
    });
  }
});

describe("notices that were claimed and not delivered", () => {
  /** A notifier of sess-A whose `send` first runs `attempt`; `delivered` holds the texts of the notices it let through. */
  function deliveryOf(attempt: (key: string) => void | Promise<void>, { lastTurnAt = null, stopWaitMs }: { lastTurnAt?: string | null; stopWaitMs?: number } = {}) {
    const delivered: string[] = [];
    const errors: unknown[] = [];
    const send = async (text: string, notice: { key: string }) => {
      await attempt(notice.key);
      delivered.push(text);
    };
    const notifier = startNotifier({ origin: "sess-A", send, isTaskSession: () => false, onError: (error) => errors.push(error), lastTurnAt, debounceMs: DEBOUNCE_MS, stopWaitMs });
    stops.push(() => notifier.stop());
    return { delivered, errors, notifier };
  }

  test("a look that ends after stop() sends nothing; the session's next notifier gets its notice once", async () => {
    await taskOf(1, "sess-A", "blocked");
    const stopped = deliveryOf(() => undefined);
    await stopped.notifier.stop();
    const next = notifierOf("sess-A");
    await next.look();
    await next.look();
    expect([stopped.delivered.length, next.sent.length]).toEqual([0, 1]);
  });

  test("stop() ends its wait for a look that is stuck", async () => {
    spyOn(cliCalls, "factoryCall").mockImplementation((() => new Promise(() => undefined)) as FactoryCall);
    const { notifier, delivered } = deliveryOf(() => undefined, { stopWaitMs: 50 });
    await notifier.stop();
    expect(delivered).toEqual([]);
  }, 15_000);

  test("interrupted work whose retry a stopped look claimed and did not make is retried by the next look", async () => {
    await taskOf(1, "sess-A", "running");
    const retried: string[] = [];
    spyOn(cliCalls, "factoryCall").mockImplementation((async (action, params, options) => {
      if (!action.endsWith(".retry")) return callInProcess(action, params, options);
      retried.push(action);
      return {};
    }) as FactoryCall);
    await deliveryOf(() => undefined).notifier.stop();
    expect(retried).toEqual([]);
    const next = notifierOf("sess-A");
    await next.look();
    expect(retried).toEqual(["tasks.retry"]);
  });

  test("a throwing send leaves only its own notice due, also when the task or scout is final", async () => {
    await taskOf(1, "sess-A", "blocked");
    await scoutOf(2, "sess-A", "the report");
    let isRefusing = true;
    const { delivered, errors, notifier } = deliveryOf((key) => {
      if (isRefusing && key.startsWith("scout:")) throw new Error("stale");
    });
    await notifier.look();
    const deliveredWhileRefusing = delivered.length;
    isRefusing = false;
    await notifier.look();
    await notifier.look();
    expect([deliveredWhileRefusing, delivered.length, delivered[1]?.includes("the report"), errors.length > 0]).toEqual([1, 2, true, true]);
  });

  test("an undelivered folded line leaves every notice it stands for due", async () => {
    process.env.MEMORY_STORE_ROOT = join(scratch, `stores-${caseSerial()}`);
    for (const n of [1, 2]) await waveOf(n, "sess-A", [{ kind: "stage", stage: "merged", reason: null }]);
    await waveOf(3, "sess-A");
    // Held by this process, as by a live runner: the open wave is not interrupted.
    await lockFile(waveLockPath(ID(3)), "held by the test");
    await deliveryOf(() => Promise.reject(new Error("refused")), { lastTurnAt: "2999-01-01T00:00:00.000Z" }).notifier.look();
    const next = notifierOf("sess-A");
    await next.look();
    expect(next.sent).toHaveLength(2);
  });

  test("a retry that was made is told although the notifier stops during the look's next retry", async () => {
    for (const n of [1, 2]) await taskOf(n, "sess-A", "running");
    let retryCount = 0;
    spyOn(cliCalls, "factoryCall").mockImplementation((async (action, params, options) => {
      if (!action.endsWith(".retry")) return callInProcess(action, params, options);
      retryCount++;
      if (retryCount === 2) void notifier.stop();
      return {};
    }) as FactoryCall);
    const { delivered, notifier } = deliveryOf(() => undefined);
    await notifier.look();
    expect([retryCount, delivered.filter((text) => text.includes("retried once")).length]).toEqual([2, 1]);
  });

  test("the notice of a retry that was made is told by a later look; the retry is not made again", async () => {
    await taskOf(1, "sess-A", "running");
    const retried: string[] = [];
    spyOn(cliCalls, "factoryCall").mockImplementation((async (action, params, options) => {
      if (!action.endsWith(".retry")) return callInProcess(action, params, options);
      retried.push(action);
      return {};
    }) as FactoryCall);
    let isRefusing = true;
    const { delivered, notifier } = deliveryOf(() => {
      if (isRefusing) throw new Error("refused");
    });
    await notifier.look();
    isRefusing = false;
    await notifier.look();
    await notifier.look();
    expect([retried.length, delivered.filter((text) => text.includes("retried once")).length]).toEqual([1, 1]);
  });
});

describe("an origin-less plan wave reports to the supervisor sessions of its repository", () => {
  test("its notices and its task's reach one session of the repository once, none of another, and wait while none is open", async () => {
    process.env.MEMORY_STORE_ROOT = join(scratch, `stores-${caseSerial()}`);
    const repo = join(scratch, "repo");
    const plan = `app/plan-${caseSerial()}`;
    const planWave = (n: number) => ({ id: ID(n), repo, tag: `p/w${n}`, plan, title: `wave ${n}`, request: "", branch: `wave-${n}`, target: "main", base: "0".repeat(40), contracts: [], origin: null, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    await createWave(planWave(1));
    await appendWaveEvent(ID(1), { kind: "stage", stage: "blocked", reason: "gates" });
    await createWave(planWave(2));
    await appendWaveEvent(ID(2), { kind: "stage", stage: "building", reason: null });
    // Held by this process, as by a live runner: the building wave is not interrupted.
    await lockFile(waveLockPath(ID(2)), "held by the test");
    await taskOf(3, null, "blocked", { wave: ID(2), plan });
    const sessionOf = (origin: string, sessionRepo: string) => {
      const sent: { key: string; origin: string }[] = [];
      const notifier = startNotifier({ origin, repo: sessionRepo, send: (_text, notice) => void sent.push({ key: notice.key, origin: notice.origin }), isTaskSession: () => false, onError: ignoreErrors, lastTurnAt: null });
      stops.push(() => notifier.stop());
      return { sent, look: () => notifier.look() };
    };
    const elsewhere = sessionOf("sess-C", join(scratch, "other"));
    await elsewhere.look();
    const [a, b] = [sessionOf("sess-A", repo), sessionOf("sess-B", repo)];
    for (const session of [a, b, a, b, elsewhere]) await session.look();
    const delivered = [...a.sent.map((each) => ({ ...each, receiver: "sess-A" })), ...b.sent.map((each) => ({ ...each, receiver: "sess-B" }))];
    const keys = delivered.map((each) => each.key.split(":").slice(0, 2).join(":")).sort();
    expect([keys, delivered.every((each) => each.origin === each.receiver), elsewhere.sent]).toEqual([[`task:${ID(3)}`, `wave:${ID(1)}`], true, []]);
  });
});

describe("a write to a final wave", () => {
  test("a plan's landing note appended after the wave settled is delivered once and starts a turn", async () => {
    process.env.MEMORY_STORE_ROOT = join(scratch, `stores-${caseSerial()}`);
    const plan = `app/plan-${caseSerial()}`;
    await createWave({ id: ID(1), repo: join(scratch, "repo"), tag: "p/w1", plan, title: "wave 1", request: "", branch: "wave-1", target: "main", base: "0".repeat(40), contracts: [], origin: "sess-A", createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
    await appendWaveEvent(ID(1), { kind: "stage", stage: "merged", reason: null });
    const sent: { key: string; startsTurn: boolean }[] = [];
    const notifier = startNotifier({ origin: "sess-A", send: (_text, notice, startsTurn) => void sent.push({ key: notice.key, startsTurn }), isTaskSession: () => false, onError: ignoreErrors, lastTurnAt: null });
    stops.push(() => notifier.stop());
    // Read, read once more, then skipped as final and delivered.
    for (let lookCount = 0; lookCount < 3; lookCount++) await notifier.look();
    const mergeNotices = sent.length;
    expect(mergeNotices).toBeGreaterThan(0);
    const landing = `plan ${plan} landed on main at ${"c".repeat(40)}`;
    await noteToSupervisor(ID(1), landing, null, "plan", card("plan", "quiet", landing));
    await notifier.look();
    await notifier.look();
    const afterLanding = sent.slice(mergeNotices).map(({ key, startsTurn }) => ({ isNote: key.startsWith(`wave:${ID(1)}:note:`), startsTurn }));
    expect(afterLanding).toEqual([{ isNote: true, startsTurn: true }]);
    const fresh = notifierOf("sess-A");
    await fresh.look();
    expect(fresh.sent).toEqual([]);
  });
});
