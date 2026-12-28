/**
 * Delivery of notices to thread supervisors against a temp factory home: binding files of the contract's shape, task
 * records with a session file holding their state, a fake `wake` (the engine is the boundary). Engine sessions without
 * a binding: delivery records of a dead or this living process, a fake engine noting its injections.
 * A look runs its action in this process: `notifier.test.ts` and `tool.test.ts` keep the CLI child it starts otherwise.
 */
import { afterAll, afterEach, expect, spyOn, type Mock } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { WakeContext } from "harness-bridge/tools";
import { pendingMessages } from "../agents/message-client.ts";
import { caseSerial, caseTests, restoreEnv, until } from "../base/base-test-kit.ts";
import { TASK_ENTRY } from "../task/core-test-kit.ts";
import { writeTask } from "../task/tasks.ts";
import { EngineError, type InjectedContext, type SessionId, type SessionSummary, type TurnId } from "harness-bridge";
import { deliveryRecordPath, readDeliveryRecord, supervisorBindingPath, type DeliveryRecord, type SupervisorBinding } from "../agents/tool-server.ts";
import { postMessage } from "../agents/message-client.ts";
import { factoryHome } from "../base/home.ts";
import * as lock from "../base/lock.ts";
import { procStart } from "../base/lock.ts";
import { claimMessages } from "../notify/supervisor-inbox.ts";
import { coderSeat } from "../wave/coder-seat.ts";
import * as waveStore from "../wave/wave-store.ts";
import { appendWaveEvent, createWave } from "../wave/wave-store.ts";
import * as cliCalls from "../actions/factory-call.ts";
import { startNotifier } from "../actions/notifier.ts";
import { startEngineSessionDelivery, startMessageReactions, startThreadSupervisors, type KeyedWake, type MessageReactions } from "../actions/thread-supervisors.ts";
import { ASSIGNMENT_ENV } from "../base/thread-record.ts";
import { callInProcess, openTestPools, orchestratedWave, type FactoryCall } from "../actions/actions-test-kit.ts";

const scratch = mkdtempSync(join(tmpdir(), "factory-thread-supervisors-test-"));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));
const savedEnv = { ...process.env };
afterAll(() => restoreEnv(savedEnv));
const stops: (() => Promise<void>)[] = [];
/** Closes the case's message host; called after all that asks it has stopped, and harmless twice. */
let closePools: () => Promise<void> = async () => {};
let factoryCalls: Mock<FactoryCall>;
afterEach(async () => {
  // A look still running reads the factory home of this case from `process.env`: it ends before the next case sets its own.
  await Promise.all(stops.splice(0).map((stop) => stop()));
  await closePools();
  factoryCalls.mockRestore();
});

const test = caseTests(() => {
  factoryCalls = spyOn(cliCalls, "factoryCall").mockImplementation(callInProcess);
  delete process.env[ASSIGNMENT_ENV];
  process.env.PI_CODING_AGENT_DIR = join(scratch, `agent-${caseSerial()}`);
  process.env.MEMORY_STORE_ROOT = join(scratch, `stores-${caseSerial()}`);
});

// Distinct in the first 8 characters: a brief names a task by them.
const taskId = (n: number) => `${String(caseSerial() * 10 + n).padStart(8, "0")}-0000-4000-8000-000000000000`;

const BLOCKED = { type: "custom", customType: "factory-state", data: { state: "blocked", round: 1, reason: "gates_failed" }, timestamp: "2026-01-01T00:01:00.000Z" };

/** A task started by `origin` whose session holds `entries`. */
async function taskOf(n: number, origin: string, entries: readonly object[]): Promise<void> {
  const sessionDir = join(process.env.PI_CODING_AGENT_DIR!, "factory", "sessions", "repo");
  const sessionId = `session-${caseSerial()}-${n}`;
  mkdirSync(sessionDir, { recursive: true });
  writeFileSync(join(sessionDir, `2026-01-01T00-00-00-000Z_${sessionId}.jsonl`), [TASK_ENTRY, ...entries].map((entry) => `${JSON.stringify(entry)}\n`).join(""));
  await writeTask({ id: taskId(n), repo: join(scratch, "repo"), branch: `task-${n}`, title: `task ${n}`, sessionId, sessionDir, createdAt: "2026-01-01T00:00:00.000Z", tag: "team/a", plan: null, wave: null, start: "", origin });
}

const blockedTaskOf = (n: number, origin: string): Promise<void> => taskOf(n, origin, [BLOCKED]);

/** A merged wave of a plan, declared by `origin`: its notice only informs. */
async function mergedPlanWaveOf(n: number, origin: string): Promise<void> {
  await createWave({ id: taskId(n), repo: join(scratch, "repo"), tag: `p/w${n}`, plan: "repo/p", title: `wave ${n}`, request: "", branch: `wave-${n}`, target: "main", base: "0".repeat(40), contracts: [], origin, createdAt: "2026-01-01T00:00:00.000Z", overrides: {} });
  await appendWaveEvent(taskId(n), { kind: "stage", stage: "merged", reason: null });
}

function bind(session: string, fields: Partial<SupervisorBinding> = {}): void {
  const binding: SupervisorBinding = { session, workspace: scratch, boundAt: Date.now(), ...fields };
  mkdirSync(join(supervisorBindingPath(session), ".."), { recursive: true });
  writeFileSync(supervisorBindingPath(session), JSON.stringify(binding));
}

/** The delivery record of `session`, whose own process is this one or, with `isGone`, one that ended. */
async function recordDeliveryOf(session: string, { isGone }: { isGone: boolean }): Promise<void> {
  const start = isGone ? "ended" : (await procStart(process.pid))!;
  const record: DeliveryRecord = { session, pid: process.pid, start };
  mkdirSync(join(deliveryRecordPath(session), ".."), { recursive: true });
  writeFileSync(deliveryRecordPath(session), JSON.stringify(record));
}

/** The outside delivery on a fake engine that knows every session but `unknown`; `onInjecting` runs before each is taken. */
function engineDelivery(onInjecting: () => Promise<void> = async () => {}) {
  const injections: ({ session: string } & InjectedContext)[] = [];
  const errors: unknown[] = [];
  const engine = {
    getSession: async (id: SessionId) => {
      if (id === "unknown") throw new EngineError("not_found", "no such session");
      return { id } as SessionSummary;
    },
    injectContext: async (id: SessionId, context: InjectedContext) => {
      await onInjecting();
      injections.push({ session: id, ...context });
      return { into: "started" as const, turn: "turn" as TurnId };
    },
  };
  const delivery = startEngineSessionDelivery({ engine, onError: (error) => errors.push(error) });
  stops.push(() => delivery.stop());
  return { injections, errors };
}

test("an engine session without a process is woken once with its notice; one with a process, a binding or unknown to the engine is not", async () => {
  const { injections, errors } = engineDelivery();
  for (const [n, session] of ["served-itself", "bound", "unknown", "idle-closed"].entries()) await blockedTaskOf(n + 1, session);
  bind("bound");
  await recordDeliveryOf("served-itself", { isGone: false });
  await recordDeliveryOf("bound", { isGone: true });
  await recordDeliveryOf("unknown", { isGone: true });
  await recordDeliveryOf("idle-closed", { isGone: true });
  await until(() => injections.length > 0 && !existsSync(deliveryRecordPath("unknown")));
  // A second notice shows that the first look has long ended and nothing was sent again.
  await blockedTaskOf(5, "idle-closed");
  await until(() => injections.length > 1);

  expect(injections.map(({ session, react }) => ({ session, react }))).toEqual([
    { session: "idle-closed", react: true },
    { session: "idle-closed", react: true },
  ]);
  expect([injections[0].text.includes(taskId(4).slice(0, 8)), injections[1].text.includes(taskId(4).slice(0, 8))]).toEqual([true, false]);
  expect(errors).toEqual([]);

  // The notice of the session with a process was left to that process.
  const ownNotices: string[] = [];
  const own = startNotifier({ origin: "served-itself", send: (brief) => void ownNotices.push(brief), isTaskSession: () => false, onError: (error) => errors.push(error), lastTurnAt: null });
  stops.push(() => own.stop());
  await own.look();
  expect(ownNotices.filter((brief) => brief.includes(taskId(1).slice(0, 8)))).toHaveLength(1);
});

/** The reactions to arrived messages beside the message host, as the tool server runs them. */
async function messageReactions(): Promise<{ errors: unknown[] }> {
  const errors: unknown[] = [];
  let reactions: MessageReactions | undefined;
  closePools = await openTestPools((message) => reactions?.arrived(message));
  reactions = startMessageReactions({ onError: (error) => errors.push(error), graceMs: 50 });
  stops.push(() => reactions!.stop());
  return { errors };
}

const caseRepo = () => join(scratch, `repo-${caseSerial()}`);

test("messages that wait in the pools before anybody serves their supervisor are delivered once, in their order", async () => {
  closePools = await openTestPools();
  const { supervisor, tellSupervisor } = await orchestratedWave(caseRepo(), "thread-a");
  const stored = [await tellSupervisor("first"), await tellSupervisor("second")];
  await closePools();

  const { errors } = await messageReactions();
  bind("thread-a");
  const wakes = recordedWakes();
  await until(async () => wakes.length > 0 && (await pendingMessages(supervisor)).length === 0);
  // A later one shows that the looks after the delivery sent nothing again.
  stored.push(await tellSupervisor("third"));
  await until(() => wakes.length >= stored.length);

  expect(wakes.map(({ key }) => key)).toEqual(stored.map(({ id }) => `message:${id}`));
  expect(errors).toEqual([]);
});

test("a bound thread whose repository cannot be read is reported and still gets its own notices; one outside a repository is not", async () => {
  const errors: unknown[] = [];
  const wakes: string[] = [];
  const delivery = startThreadSupervisors({ wake: async (session) => void wakes.push(session), onError: (error) => errors.push(error) });
  stops.push(() => delivery.stop());
  const missing = join(scratch, "no-such-folder");
  await blockedTaskOf(1, "thread-a");
  await blockedTaskOf(2, "thread-b");
  bind("thread-a", { workspace: missing });
  bind("thread-b");
  await until(() => wakes.length === 2);

  expect(wakes.toSorted()).toEqual(["thread-a", "thread-b"]);
  expect(errors.map(String)).toEqual([expect.stringContaining(missing)]);
});

test("a message to a private pool's supervisor wakes the bound thread once; one whose wake failed comes again before a later one", async () => {
  const { supervisor, tellSupervisor } = await orchestratedWave(caseRepo(), "thread-a");
  const { errors } = await messageReactions();
  const wakes: KeyedWake[] = [];
  const secondStored = Promise.withResolvers<void>();
  const wake = async (_session: string, context: KeyedWake) => {
    wakes.push(context);
    if (wakes.length !== 1) return;
    await secondStored.promise;
    throw new Error("the engine is unreachable");
  };
  const wakeErrors: unknown[] = [];
  const delivery = startThreadSupervisors({ wake, onError: (error) => wakeErrors.push(error) });
  stops.push(() => delivery.stop());
  bind("thread-a");
  const first = await tellSupervisor("first message");
  await until(() => wakes.length === 1);
  const second = await tellSupervisor("second message");
  secondStored.resolve();
  await until(() => wakes.length === 3);
  // A third shows that the looks after the delivery sent nothing again.
  const third = await tellSupervisor("third message");
  await until(() => wakes.length === 4);

  expect(wakes.map(({ key, react }) => [key, react])).toEqual([first, first, second, third].map(({ id }) => [`message:${id}`, true]));
  expect(wakes[1].text).toContain("first message");
  await until(async () => (await pendingMessages(supervisor)).length === 0);
  expect([errors.length, wakeErrors.length]).toEqual([0, 1]);
});

/** What was last written about a claimed message. */
const lastClaimAction = (): string => (JSON.parse(readFileSync(join(factoryHome(), "message-claims.jsonl"), "utf8").trimEnd().split("\n").at(-1)!) as { op: string }).op;

test("a session that takes over as supervisor gets what the earlier one was not given", async () => {
  const { supervise, tellSupervisor } = await orchestratedWave(caseRepo(), "thread-a");
  await messageReactions();
  const wakes: [string, boolean][] = [];
  const supervisorChanged = Promise.withResolvers<void>();
  const wake = async (session: string, { text }: KeyedWake) => {
    wakes.push([session, text.includes("left over")]);
    if (session !== "thread-a") return;
    await supervisorChanged.promise;
    throw new Error("the thread is gone");
  };
  const delivery = startThreadSupervisors({ wake, onError: () => {} });
  stops.push(() => delivery.stop());
  bind("thread-a");
  await tellSupervisor("left over");
  await until(() => wakes.length === 1);
  // Before the refusal: no later look of thread-a claims the message again.
  await supervise(["thread-b", "thread-a"]);
  supervisorChanged.resolve();
  // While thread-a's notifier holds the message, thread-b's first look leaves it alone.
  await until(() => lastClaimAction() === "remove");
  bind("thread-b");
  await until(() => wakes.length === 2);

  expect(wakes).toEqual([
    ["thread-a", true],
    ["thread-b", true],
  ]);
});

test("a closed session's message waits: an engine session is woken with it once, also for one stored before the start; an unknown one keeps it", async () => {
  const closed = await orchestratedWave(caseRepo(), "closed");
  const unknown = await orchestratedWave(caseRepo(), "unknown");
  closePools = await openTestPools();
  await unknown.tellSupervisor("for nobody the engine knows");
  await closed.tellSupervisor("stored before");
  await closePools();
  const { injections, errors } = engineDelivery();
  await messageReactions();
  await until(() => injections.length === 1);
  await until(() => !existsSync(deliveryRecordPath("closed")));
  await closed.tellSupervisor("stored after");
  await until(() => injections.length === 2);

  const told = injections.map(({ session, react, text }) => [session, react, text.includes("stored before"), text.includes("stored after")]);
  expect(told).toEqual([
    ["closed", true, true, false],
    ["closed", true, false, true],
  ]);
  expect((await pendingMessages(unknown.supervisor)).map(({ message }) => message.text)).toEqual(["for nobody the engine knows"]);
  expect(errors).toEqual([]);
});

test("a waiting message leaves a bound session and the record of a living process as they are", async () => {
  bind("bound");
  await recordDeliveryOf("served-itself", { isGone: false });
  closePools = await openTestPools();
  for (const session of ["bound", "served-itself"]) await (await orchestratedWave(caseRepo(), session)).tellSupervisor("hello");
  await closePools();
  await messageReactions();
  // Its look serves the posts in the order they are listed: the others were judged once a look has ended.
  await Bun.sleep(100);
  await stops.pop()!();

  expect(existsSync(deliveryRecordPath("bound"))).toBe(false);
  expect(await readDeliveryRecord("served-itself")).toMatchObject({ pid: process.pid });
});

test("a session gets no delivery record while a live process delivers any message to it, but one once that process is dead", async () => {
  const [first, second] = [await orchestratedWave(caseRepo(), "terminal"), await orchestratedWave(caseRepo(), "terminal")];
  closePools = await openTestPools();
  await first.tellSupervisor("queued in the terminal");
  const terminal = Bun.spawn(["sleep", "600"]);
  try {
    expect(await claimMessages("terminal", { notifier: "terminal", pid: terminal.pid })).toHaveLength(1);
    // From another post, and claimed by nobody.
    await second.tellSupervisor("behind it");
    await closePools();
    await messageReactions();
    await Bun.sleep(200);
    await stops.pop()!();
    expect(existsSync(deliveryRecordPath("terminal"))).toBe(false);
  } finally {
    terminal.kill();
    await terminal.exited;
  }
  await closePools();
  await messageReactions();
  await until(() => existsSync(deliveryRecordPath("terminal")));
});

test("the look pokes the wave of an orchestrator whose waking message was stored without a poke, not one with a plain message", async () => {
  const pokeWave = spyOn(waveStore, "pokeWave").mockResolvedValue(true);
  try {
    const woken = await orchestratedWave(caseRepo(), "thread-a");
    const plain = await orchestratedWave(caseRepo(), "thread-a");
    closePools = await openTestPools();
    await plain.tellOrchestrator("by the way");
    await woken.tellOrchestrator("change the goal", { author: "owner" });
    expect(pokeWave).not.toHaveBeenCalled();
    await closePools();

    const { errors } = await messageReactions();
    await until(() => pokeWave.mock.calls.length > 0);
    await stops.pop()!();
    expect(pokeWave.mock.calls.map(([wave]) => wave)).toEqual([woken.wave]);
    expect(errors).toEqual([]);
  } finally {
    pokeWave.mockRestore();
  }
});

/** Stands in for the task runners started: each holds its task's lock until the case ends. */
function heldTaskRunners() {
  const started: [task: string, command: string][] = [];
  const startRunner = spyOn(lock, "startRunner").mockImplementation(async (runner) => {
    const [, task, , sessionId] = runner.argv;
    started.push([task, runner.argv.at(-1)!]);
    // It ends with its input, so also when this process dies.
    const holder = Bun.spawn(["sh", "-c", "read _", "sh", sessionId], { stdin: "pipe" });
    stops.push(async () => {
      holder.kill();
      await holder.exited;
    });
    await lock.handLockFile(runner.lock, holder.pid);
  });
  stops.push(async () => startRunner.mockRestore());
  return started;
}

/** The supervisor's plain message to the coder of the lone task `n`. */
async function tellCoder(n: number, text: string): Promise<void> {
  const { pool, partner, post } = (await coderSeat({ id: taskId(n), wave: null }))!;
  await postMessage({ kind: "message", pool, from: partner, to: post, text });
}

test("a message waiting for a resting task starts one runner although the arrival and the look both see it", async () => {
  const started = heldTaskRunners();
  await blockedTaskOf(1, "thread-a");
  const { errors } = await messageReactions();
  await tellCoder(1, "go on");
  await until(() => started.length > 0);
  // The look follows the arrival after 50 ms.
  await Bun.sleep(300);
  expect(started).toEqual([[taskId(1), "/factory messages"]]);
  expect(errors).toEqual([]);
});

test("a message that takes its task not up starts none; one stored while the tool server was down is found by the look", async () => {
  const started = heldTaskRunners();
  const cancelledLater = { ...BLOCKED, data: { ...BLOCKED.data, state: "cancelled" }, timestamp: "2999-01-01T00:00:00.000Z" };
  const waiting = [
    { type: "custom", customType: "factory-question", data: { text: "Which table?", message: "the-question" }, timestamp: "2026-01-01T00:01:00.000Z" },
    { type: "custom", customType: "factory-state", data: { state: "waiting_answer", round: 1, reason: "question" }, timestamp: "2026-01-01T00:01:00.000Z" },
  ];
  await taskOf(1, "thread-a", [cancelledLater]);
  await taskOf(2, "thread-a", waiting);
  await blockedTaskOf(3, "thread-a");
  closePools = await openTestPools();
  for (const n of [1, 2, 3]) await tellCoder(n, `message ${n}`);
  await closePools();
  expect(started).toEqual([]);

  const { errors } = await messageReactions();
  await until(() => started.length > 0);
  // A stop waits for the look, which serves the other posts too.
  await stops.splice(1, 1)[0]();
  expect(started).toEqual([[taskId(3), "/factory messages"]]);
  expect(errors).toEqual([]);
});

test("a session whose own process comes back during the delivery gets the notice once", async () => {
  const ownNotices: string[] = [];
  const { injections, errors } = engineDelivery(async () => {
    await recordDeliveryOf("returning", { isGone: false });
    // Slower than the delivery from outside, which would therefore be the one to claim the later notice if it still looked.
    const own = startNotifier({ origin: "returning", send: (brief) => void ownNotices.push(brief), isTaskSession: () => false, onError: console.error, lastTurnAt: null, debounceMs: 1_000 });
    stops.push(() => own.stop());
    await own.look();
  });
  await blockedTaskOf(1, "returning");
  await recordDeliveryOf("returning", { isGone: true });
  await until(() => injections.length > 0);
  // From here on its own process delivers alone.
  await blockedTaskOf(2, "returning");
  await until(() => ownNotices.length > 0);

  const holds = (text: string, n: number) => text.includes(taskId(n).slice(0, 8));
  expect(injections.map(({ text }) => [holds(text, 1), holds(text, 2)])).toEqual([[true, false]]);
  expect(ownNotices.map((brief) => [holds(brief, 1), holds(brief, 2)])).toEqual([[false, true]]);
  expect(errors).toEqual([]);
});

test("an injection the engine refuses as conflict is followed by a later one with the same notice", async () => {
  let isRefused = false;
  const changeWritten = Promise.withResolvers<void>();
  const { injections, errors } = engineDelivery(async () => {
    if (isRefused) return;
    isRefused = true;
    await changeWritten.promise;
    throw new EngineError("conflict", "another program has the session open");
  });
  await blockedTaskOf(1, "busy");
  await recordDeliveryOf("busy", { isGone: true });
  await until(() => isRefused);
  // Written before the refusal is answered: whatever starts the next look, its injection holds the refused notice and the new one.
  await blockedTaskOf(2, "busy");
  changeWritten.resolve();
  await until(() => injections.length > 0);

  expect([1, 2].map((n) => injections[0].text.includes(taskId(n).slice(0, 8)))).toEqual([true, true]);
  expect(errors).toHaveLength(1);
});

test("a session whose work has all ended is no longer served", async () => {
  engineDelivery();
  await recordDeliveryOf("finished", { isGone: true });
  await until(() => !existsSync(deliveryRecordPath("finished")));
});

/** The wakes of a delivery started here, which refuses none. */
function recordedWakes(): KeyedWake[] {
  const wakes: KeyedWake[] = [];
  const delivery = startThreadSupervisors({ wake: async (_session, context) => void wakes.push(context), onError: console.error });
  stops.push(() => delivery.stop());
  return wakes;
}

test("a long question arrives whole, its transcript line short, and starts a turn", async () => {
  const question = `Which table?\n\n${"- an option and what it implies\n".repeat(40)}\nThe last option`;
  const asked = [
    { type: "custom", customType: "factory-question", data: { text: question }, timestamp: "2026-01-01T00:01:00.000Z" },
    { type: "custom", customType: "factory-state", data: { state: "waiting_answer", round: 1, reason: "question" }, timestamp: "2026-01-01T00:01:00.000Z" },
  ];
  const wakes = recordedWakes();
  await taskOf(1, "thread-a", asked);
  bind("thread-a");
  await until(() => wakes.length > 0);

  const [{ text, summary, react }] = wakes;
  expect(text).toContain(question);
  expect(text).toContain("tasks.message");
  expect([summary.length <= 500, summary.includes("\n"), react]).toEqual([true, false, true]);
});

test("a thread's looks build no tree and deliver its notices", async () => {
  const wakes = recordedWakes();
  await blockedTaskOf(1, "thread-a");
  bind("thread-a");
  await until(() => wakes.length > 0);

  expect(wakes[0].text).toContain(taskId(1).slice(0, 8));
  const looks = factoryCalls.mock.calls.flatMap(([action], index) => (action === "notices.pending" ? [factoryCalls.mock.results[index].value as Promise<{ tree: unknown }>] : []));
  expect((await looks[0]).tree).toBeNull();
});

test("a look with informing notices only starts no turn", async () => {
  const wakes = recordedWakes();
  for (const n of [1, 2]) await mergedPlanWaveOf(n, "thread-a");
  bind("thread-a");
  await until(() => wakes.length > 0);

  expect(wakes.map(({ text, react }) => [text.includes("p/w1"), text.includes("p/w2"), react])).toEqual([[true, true, false]]);
});

test("a refused wake is followed by a later wake with the same notices", async () => {
  const lines: string[] = [];
  const errors: unknown[] = [];
  const changeWritten = Promise.withResolvers<void>();
  const wake = async (_session: string, { summary: line }: WakeContext) => {
    lines.push(line);
    if (lines.length > 1) return;
    await changeWritten.promise;
    throw new Error("the engine is unreachable");
  };
  const delivery = startThreadSupervisors({ wake, onError: (error) => errors.push(error) });
  stops.push(() => delivery.stop());

  for (const n of [1, 2]) await blockedTaskOf(n, "thread-a");
  bind("thread-a");
  await until(() => lines.length === 1);
  // Written before the refusal is answered: whatever starts the next look, its wake holds the refused notices and the new one.
  await blockedTaskOf(3, "thread-a");
  changeWritten.resolve();
  await until(() => lines.length > 1);

  const heldTasks = lines.map((line) => [1, 2, 3].filter((n) => line.includes(taskId(n).slice(0, 8))));
  expect([heldTasks, errors.length]).toEqual([[[1, 2], [1, 2, 3]], 1]);
});

test("stop waits for the running wake of a session whose binding went just before", async () => {
  const events: string[] = [];
  const wakeEnd = Promise.withResolvers<void>();
  const wake = async () => {
    events.push("wake started");
    await wakeEnd.promise;
    events.push("wake ended");
  };
  const delivery = startThreadSupervisors({ wake, onError: console.error });
  stops.push(() => delivery.stop());
  await blockedTaskOf(1, "thread-a");
  bind("thread-a");
  await until(() => events.length > 0);

  rmSync(supervisorBindingPath("thread-a"));
  // Nothing shows that the removal was seen: a pause too short for it makes the test pass, never fail.
  await Bun.sleep(200);
  const stopping = delivery.stop().then(() => events.push("stopped"));
  await Bun.sleep(50);
  wakeEnd.resolve();
  await stopping;
  expect(events).toEqual(["wake started", "wake ended", "stopped"]);
});

test("a bound session is woken once per notice with one short line; after its binding goes, nothing", async () => {
  const wakes: { session: string; line: string }[] = [];
  const errors: unknown[] = [];
  const delivery = startThreadSupervisors({ wake: async (session, { summary: line }) => void wakes.push({ session, line }), onError: (error) => errors.push(error) });
  stops.push(() => delivery.stop());

  bind("thread-a");
  await blockedTaskOf(1, "thread-a");
  await until(() => wakes.length > 0);
  // The digest rewrites the binding in place: the same notifier goes on, the first notice is not delivered again.
  bind("thread-a", { seen: { "brainstorm-1": 3 } });
  await blockedTaskOf(2, "thread-a");
  await until(() => wakes.length > 1);

  rmSync(supervisorBindingPath("thread-a"));
  await blockedTaskOf(3, "thread-a");
  bind("thread-b");
  await blockedTaskOf(4, "thread-b");
  await until(() => wakes.some((wake) => wake.session === "thread-b"));
  // Heard by its watch, no sooner than a notifier that went on for thread-a would have looked.
  await blockedTaskOf(5, "thread-b");
  await until(() => wakes.filter((wake) => wake.session === "thread-b").length > 1);

  const linesOf = (session: string) => wakes.filter((wake) => wake.session === session).map((wake) => wake.line);
  const holds = (line: string | undefined, n: number) => line?.includes(taskId(n).slice(0, 8)) ?? false;
  const linesA = linesOf("thread-a");
  expect(linesA).toHaveLength(2);
  expect([holds(linesA[0], 1), holds(linesA[0], 2), holds(linesA[1], 2), holds(linesA[1], 1)]).toEqual([true, false, true, false]);
  expect(wakes.every((wake) => wake.line.length <= 500 && !wake.line.includes("\n"))).toBe(true);
  expect(wakes.some((wake) => holds(wake.line, 3))).toBe(false);
  expect(errors).toEqual([]);
});
