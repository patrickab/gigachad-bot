// Run hooks of the Pi engine end to end, on the fake Pi's native mode with throwaway agent and state dirs: a failed
// run's end without a final text, onUsage once per turn's usage update, never an empty context once the open message
// reported usage, attachHooks taking over on a second connection, hooks that throw, and hooks that survive their
// service being replaced, also many times without an event in between and with a run ending before the hook is back.
// A step no client holds `afterStep` for interrupts its turn after the grace period, one a client decides never does
// (the service's clock is advanced, `advancedClockModule.ts`).
// onRunEnd once per run end with its result, `continue`, and the `stop` of both hooks are the conformance kit's
// (`src/conformance/runHooks.ts`). No process is left after the services stop.
import { afterAll, expect, spyOn, test } from "bun:test";
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import {
  EngineError,
  type AgentDefinition,
  type DialogRequest,
  type Engine,
  type EngineEvent,
  type HarnessId,
  type ModelId,
  type RunEnd,
  type RunEndDecision,
  type RunHooks,
  type RunUsage,
  type SessionId,
  type TurnId,
  type TurnResult,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { connectService, stopService, type ServiceClient } from "../../src/pi/client";
import { PiEngine } from "../../src/pi/engine";
import { STEP_CLIENT_GRACE_MS } from "../../src/pi/service/stepHooks";
import { ADVANCE_CLOCK_METHOD } from "./advancedClockModule";
import {
  RUN_USAGE_METHODS,
  STEP_HOOK_METHODS,
  TOOL_LIMIT_METHODS,
  VISIBILITY_METHODS,
  type NextAskInput,
  type RunUsageReport,
} from "../../src/pi/wire/operations";
import { servicePaths } from "../../src/pi/wire/paths";
import type { ServiceMethod } from "../../src/pi/wire/protocol";
import {
  askDialog,
  FAKE_PI_MODEL,
  fakePiNativeCommand,
  fakePiPrompt,
  failingTurn,
  reply,
  streamedText,
  streamedUsage,
  writeFileToolCall,
} from "../support/fakePi";
import { startQuietService } from "../support/quietService";
import { createFakeSession, sendText } from "../support/piSessions";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TURN_TIMEOUT_MS = 30_000;
/** How long a test watches for a hook call that must not come. */
const NO_FURTHER_CALL_MS = 1_000;
/** More losses in a row than the failed attempts after which a hook gives up. */
const SERVICE_LOSSES = 7;
const SOCKET_POLL_MS = 10;
const GROUP_MODULE = join(import.meta.dir, "operationGroupModule.ts");
const CLOCK_MODULE = join(import.meta.dir, "advancedClockModule.ts");
/** Longer than the hook's long poll, so the service has heard from the client again. */
const NEXT_POLL_MS = 11_000;
/** Longer than two of the service's checks for a client that is gone. */
const CLIENT_CHECK_WAIT_MS = 2_500;

const root = await mkdtemp(join(tmpdir(), "pi-run-hooks-"));
const workspace = join(root, "workspace");
await mkdir(workspace);
const stateDirs: string[] = [];
const openEngines: Engine[] = [];

type Directories = { agentDir: string; stateDir: string };

/** For the tests that leave their service running. */
const sharedDirectories = await newDirectories();
await startQuietService(sharedDirectories);

async function newDirectories(): Promise<Directories> {
  const caseDirectory = join(root, `case-${stateDirs.length + 1}`);
  const directories = { agentDir: join(caseDirectory, "agent"), stateDir: join(caseDirectory, "state") };
  await mkdir(directories.agentDir, { recursive: true });
  stateDirs.push(directories.stateDir);
  return directories;
}

async function connect(directories: Directories): Promise<Engine> {
  const engine = await connectPi({ ...directories, piCommand: fakePiNativeCommand() });
  openEngines.push(engine);
  return engine;
}

afterAll(async () => {
  await Promise.all(openEngines.map((engine) => engine.close()));
  await Promise.all(stateDirs.map((stateDir) => stopService(stateDir)));
  expect(await processesUnder(root)).toEqual([]);
  await rm(root, { recursive: true, force: true });
});

async function processesUnder(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "");
}

async function newSession(engine: Engine, hooks?: RunHooks): Promise<SessionId> {
  return createFakeSession(engine, { agent: AGENT, workspace, hooks });
}

function send(engine: Engine, session: SessionId, prompt: string, delivery?: "queue"): Promise<TurnId> {
  return sendText(engine, session, prompt, delivery);
}

/** Entries recorded by a hook, awaited by count. */
class Recording<Entry> {
  readonly entries: Entry[] = [];
  private wakeWaiters: (() => void)[] = [];

  add(entry: Entry): void {
    this.entries.push(entry);
    for (const wake of this.wakeWaiters.splice(0)) wake();
  }

  async untilCount(count: number): Promise<Entry[]> {
    while (this.entries.length < count) await new Promise<void>((resolve) => this.wakeWaiters.push(resolve));
    return this.entries;
  }

  async until(isWanted: (entry: Entry) => boolean): Promise<void> {
    while (!this.entries.some(isWanted)) await new Promise<void>((resolve) => this.wakeWaiters.push(resolve));
  }
}

/** Records every run end and answers `done`. */
function recordingRunEnds() {
  const runEnds = new Recording<RunEnd>();
  const onRunEnd = (runEnd: RunEnd): RunEndDecision => {
    runEnds.add(runEnd);
    return { action: "done" };
  };
  return { runEnds, onRunEnd };
}

test(
  "onRunEnd gets no final text for a failed run",
  async () => {
    const engine = await connect(sharedDirectories);
    const { runEnds, onRunEnd } = recordingRunEnds();
    const session = await newSession(engine, { onRunEnd });

    const turn = await send(engine, session, fakePiPrompt(failingTurn("the model broke")));
    const result = await engine.awaitTurn(turn);

    expect(result).toMatchObject({ status: "failed", reason: "error" });
    expect(await runEnds.untilCount(1)).toEqual([{ session, turn, result, finalText: null }]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "onUsage reports each turn's usage once",
  async () => {
    const engine = await connect(sharedDirectories);
    const usages = new Recording<RunUsage>();
    const onUsage = (usage: RunUsage) => {
      usages.add(usage);
      return "continue" as const;
    };
    const session = await newSession(engine, { onUsage });

    const first = await send(engine, session, fakePiPrompt(reply("one")));
    const firstResult = await engine.awaitTurn(first);
    await usages.untilCount(1);
    const second = await send(engine, session, fakePiPrompt(reply("two")));
    const secondResult = await engine.awaitTurn(second);
    await usages.untilCount(2);
    await Bun.sleep(NO_FURTHER_CALL_MS);

    expect(usages.entries.map((usage) => usage.turn)).toEqual([first, second]);
    const reportedResults: TurnResult[] = usages.entries.map((usage) => ({ status: "completed", usage: usage.run }));
    expect(reportedResults).toEqual([firstResult, secondResult]);
    for (const usage of usages.entries) expect(usage.context.usedTokens).toBeGreaterThan(0);
  },
  TURN_TIMEOUT_MS,
);

/** The next dialog the events announce; the service took every earlier Pi event of its session by then. */
async function nextDialogRequest(events: AsyncIterator<EngineEvent>): Promise<DialogRequest> {
  while (true) {
    const step = await events.next();
    if (step.done) throw new Error("The events ended before a dialog was requested");
    if (step.value.type === "dialog.requested") return step.value.request;
  }
}

function isSameReport(usage: RunUsage, report: RunUsageReport): boolean {
  const isSameContext = usage.context.usedTokens === report.context.usedTokens;
  return usage.turn === report.turn && Bun.deepEquals(usage.run, report.run) && isSameContext;
}

test(
  "onUsage never names an empty context once the open message reported usage, also after its later deltas",
  async () => {
    const directories = sharedDirectories;
    const client = await connectService({ ...directories, piCommand: fakePiNativeCommand() });
    const engine = new PiEngine(client);
    openEngines.push(engine);
    const usages = new Recording<RunUsage>();
    const onUsage = (usage: RunUsage) => {
      usages.add(usage);
      return "continue" as const;
    };
    const session = await newSession(engine, { onUsage });
    const events = engine.events({ session })[Symbol.asyncIterator]();
    const prompt = fakePiPrompt(
      streamedUsage([1_100], { pauseMs: 0 }),
      streamedText(["further", " deltas"], { pauseMs: 0 }),
      askDialog({ kind: "confirm", title: "Go on?", message: "The message stays open until answered" }),
    );

    const turn = await send(engine, session, prompt);
    const dialog = await nextDialogRequest(events);
    await events.return?.();
    // The fake waits for the answer with its message open, so the latest report stays until the hook has seen it.
    const { report: whileOpen } = await client.call(RUN_USAGE_METHODS.next, { id: session });
    await usages.until((usage) => isSameReport(usage, whileOpen!));
    await engine.answerDialog(dialog.requestId, { cancelled: true });
    const result = await engine.awaitTurn(turn);
    if (result.status !== "completed") throw new Error(`The turn ended ${result.status}`);
    await usages.until((usage) => Bun.deepEquals(usage.run, result.usage));

    expect(usages.entries.filter((usage) => usage.context.usedTokens === 0)).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "attachHooks on a second connection takes over a session whose creating connection closed",
  async () => {
    const directories = sharedDirectories;
    const creator = await connect(directories);
    const creatorHooks = recordingRunEnds();
    const session = await newSession(creator, { onRunEnd: creatorHooks.onRunEnd });
    await creator.close();

    const second = await connect(directories);
    const { runEnds, onRunEnd } = recordingRunEnds();
    await second.attachHooks(session, { onRunEnd });
    const turn = await send(second, session, fakePiPrompt(reply("seen by the second connection")));

    expect((await runEnds.untilCount(1))[0]).toMatchObject({ session, turn, finalText: "seen by the second connection" });
    expect(creatorHooks.runEnds.entries).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);

/** Collects what is logged as an error while the test runs. */
function recordingErrorLog() {
  const logged = new Recording<unknown[]>();
  const log = spyOn(console, "error").mockImplementation((...parts: unknown[]) => logged.add(parts));
  return { logged, [Symbol.dispose]: () => log.mockRestore() };
}

/** An `EngineError` too: a hook's own `not_found` must not pass for a session that is gone. */
const HOOK_FAILURE = new EngineError("not_found", "the hook found nothing");
function throwingHook(): never {
  throw HOOK_FAILURE;
}

test.each<[string, RunHooks, TurnResult["status"], boolean]>([
  ["beforeTool", { beforeTool: { decide: throwingHook } }, "completed", false],
  ["afterStep", { afterStep: throwingHook }, "completed", true],
  ["onRunEnd", { onRunEnd: throwingHook }, "completed", true],
  ["onUsage", { onUsage: throwingHook }, "completed", true],
])(
  "a throwing %s counts as its neutral answer and its error is logged with the session",
  async (hookName, hooks, status, isFileWritten) => {
    using errorLog = recordingErrorLog();
    const engine = await connect(sharedDirectories);
    const session = await newSession(engine, hooks);
    const writtenFile = join(root, `throwing-${hookName}.txt`);

    const turn = await send(engine, session, writeFileToolCall(writtenFile, "text"));
    expect((await engine.awaitTurn(turn)).status).toBe(status);
    const isHookFailure = ([line, error]: unknown[]): boolean =>
      String(line).includes(session) && String(line).includes(hookName) && error === HOOK_FAILURE;
    await errorLog.logged.until(isHookFailure);

    expect(existsSync(writtenFile)).toBe(isFileWritten);
    expect((await engine.getSession(session)).status).toBe("idle");
  },
  TURN_TIMEOUT_MS,
);

test(
  "a follow-up action that fails is logged with the session",
  async () => {
    using errorLog = recordingErrorLog();
    const refusal = new EngineError("unavailable", "the message was refused");
    const engine = await connect(sharedDirectories);
    engine.send = () => Promise.reject(refusal);
    const sender = await connect(sharedDirectories);
    const session = await newSession(engine, { onRunEnd: () => ({ action: "continue", message: "go on" }) });

    await send(sender, session, fakePiPrompt(reply("one")));

    await errorLog.logged.until(([line, error]) => String(line).includes(session) && error === refusal);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a hooked connection closed while a turn runs logs no error",
  async () => {
    using errorLog = recordingErrorLog();
    const engine = await connect(sharedDirectories);
    const other = await connect(sharedDirectories);
    const asked = new Recording<string>();
    const session = await newSession(engine, {
      beforeTool: { decide: (call) => (asked.add(call.callId), new Promise(() => {})) },
      onUsage: () => "continue",
      onRunEnd: () => ({ action: "done" }),
    });
    const turn = await send(engine, session, writeFileToolCall(join(root, "undecided.txt"), "text"));
    await asked.untilCount(1);

    await engine.close();
    await other.interrupt(session);
    await other.awaitTurn(turn);

    expect(errorLog.logged.entries).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a throwing hook does not end the connection's hooks: later runs still reach them",
  async () => {
    const engine = await connect(sharedDirectories);
    const runEnds = new Recording<RunEnd>();
    const usages = new Recording<RunUsage>();
    const session = await newSession(engine, {
      onRunEnd: (runEnd) => {
        runEnds.add(runEnd);
        throw new Error("run end hook failed");
      },
      onUsage: (usage) => {
        usages.add(usage);
        throw new Error("usage hook failed");
      },
    });

    const first = await send(engine, session, fakePiPrompt(reply("one")));
    expect((await engine.awaitTurn(first)).status).toBe("completed");
    await Promise.all([runEnds.untilCount(1), usages.untilCount(1)]);
    const second = await send(engine, session, fakePiPrompt(reply("two")));
    expect((await engine.awaitTurn(second)).status).toBe("completed");

    expect((await runEnds.untilCount(2)).map((runEnd) => runEnd.turn)).toEqual([first, second]);
    expect((await usages.untilCount(2)).map((usage) => usage.turn)).toEqual([first, second]);
    expect((await engine.getSession(session)).status).toBe("idle");
  },
  TURN_TIMEOUT_MS,
);

test(
  "hooks keep following their session when a newer client replaces the idle service",
  async () => {
    const directories = await newDirectories();
    const engine = await connect(directories);
    const { runEnds, onRunEnd } = recordingRunEnds();
    const session = await newSession(engine, { onRunEnd });
    const before = await send(engine, session, fakePiPrompt(reply("before")));
    await runEnds.untilCount(1);
    // The hook hears of the run's end before the session is free; only `awaitTurn` answers once the service is idle.
    await engine.awaitTurn(before);

    const newerLaunch = { ...directories, piCommand: fakePiNativeCommand(), extraModules: [GROUP_MODULE] };
    const newer = new PiEngine(await connectService(newerLaunch));
    openEngines.push(newer);
    const after = await send(newer, session, fakePiPrompt(reply("after")));

    expect((await runEnds.untilCount(2)).map((runEnd) => [runEnd.turn, runEnd.finalText])).toEqual([
      [before, "before"],
      [after, "after"],
    ]);
  },
  TURN_TIMEOUT_MS,
);

/** Resolves once the hooks of the engine's sessions alone started the next service and reached it. */
async function hooksReachedService(engine: Engine, session: SessionId, stateDir: string): Promise<void> {
  const { socket } = servicePaths(stateDir);
  while (!existsSync(socket)) await Bun.sleep(SOCKET_POLL_MS);
  // Answered after the hooks' own calls, which were sent first on this connection.
  await engine.getSession(session);
}

/** Stops the service again and again; once this resolves the hooks follow their sessions on the last one. */
async function loseServices(engine: Engine, session: SessionId, stateDir: string): Promise<void> {
  for (let loss = 0; loss < SERVICE_LOSSES; loss++) {
    await hooksReachedService(engine, session, stateDir);
    await stopService(stateDir);
  }
  await hooksReachedService(engine, session, stateDir);
}

test(
  "onRunEnd and beforeTool each keep following their session when its service is lost many times without an event in between",
  async () => {
    const directories = await newDirectories();
    const engine = await connect(directories);
    const calls = new Recording<string>();
    // A session per hook: with `onRunEnd` alone a session has no gate, its write lands without anyone deciding it.
    const hooksByName: Record<string, RunHooks> = {
      onRunEnd: { onRunEnd: () => (calls.add("onRunEnd"), { action: "done" }) },
      beforeTool: { beforeTool: { decide: () => (calls.add("beforeTool"), { allow: true }) } },
    };
    const sessionsByHook = new Map<string, SessionId>();
    for (const [hookName, hooks] of Object.entries(hooksByName)) {
      sessionsByHook.set(hookName, await newSession(engine, hooks));
    }

    await loseServices(engine, sessionsByHook.get("onRunEnd")!, directories.stateDir);

    for (const [hookName, session] of sessionsByHook) {
      const writtenFile = join(directories.stateDir, `${hookName}.txt`);
      const turn = await send(engine, session, writeFileToolCall(writtenFile, "text"));
      await calls.until((call) => call === hookName);
      expect((await engine.awaitTurn(turn)).status).toBe("completed");
      expect(await readFile(writtenFile, "utf8")).toBe("text");
    }
    expect(calls.entries).toEqual(["onRunEnd", "beforeTool"]);
  },
  TURN_TIMEOUT_MS,
);

/** An engine whose service calls, those of its hooks included, wait from `hold` until `release`. */
async function engineWithHeldCalls(directories: Directories) {
  const client = await connectService({ ...directories, piCommand: fakePiNativeCommand() });
  let released = Promise.resolve();
  let release = (): void => {};
  const holding = Object.assign(Object.create(client) as ServiceClient, {
    call: async <Input, Output>(method: ServiceMethod<Input, Output>, input: NoInfer<Input>): Promise<Output> => {
      await released;
      return client.call(method, input);
    },
  });
  const engine = new PiEngine(holding);
  openEngines.push(engine);
  const hold = (): void => {
    released = new Promise((resolve) => (release = resolve));
  };
  return { engine, hold, release: () => release() };
}

test(
  "onRunEnd reports a run that ended while the connection was lost before the hook saw any event",
  async () => {
    const directories = await newDirectories();
    const { engine, hold, release } = await engineWithHeldCalls(directories);
    const { runEnds, onRunEnd } = recordingRunEnds();
    const session = await newSession(engine, { onRunEnd });

    hold();
    await stopService(directories.stateDir);
    const other = await connect(directories);
    const missed = await send(other, session, fakePiPrompt(reply("ended unseen")));
    await other.awaitTurn(missed);
    release();

    expect((await runEnds.untilCount(1))[0]).toMatchObject({ session, turn: missed, finalText: "ended unseen" });
    const next = await send(other, session, fakePiPrompt(reply("ended seen")));
    await runEnds.until((runEnd) => runEnd.turn === next);
    expect(runEnds.entries.map((runEnd) => runEnd.turn)).toEqual([missed, next]);
  },
  TURN_TIMEOUT_MS,
);

/** A client whose event streams cannot be opened, so a run hook's registration fails once the session exists. */
async function engineRefusingEvents(directories: Directories, failure: Error): Promise<Engine> {
  const client = await connectService({ ...directories, piCommand: fakePiNativeCommand() });
  const refusing = Object.assign(Object.create(client) as ServiceClient, {
    events: () => {
      throw failure;
    },
  });
  const engine = new PiEngine(refusing);
  openEngines.push(engine);
  return engine;
}

/** An engine on an older service: it lacks `missingMethods`, as the client reports it. */
async function engineWithoutMethods(directories: Directories, missingMethods: readonly string[]): Promise<Engine> {
  const client = await connectService({ ...directories, piCommand: fakePiNativeCommand() });
  const missing = new Set<string>(missingMethods);
  const older = Object.assign(Object.create(client) as ServiceClient, {
    call: async <Input, Output>(method: ServiceMethod<Input, Output>, input: NoInfer<Input>): Promise<Output> => {
      if (missing.has(method)) throw new EngineError("outdated", `no method ${method}`);
      return client.call(method, input);
    },
  });
  const engine = new PiEngine(older);
  openEngines.push(engine);
  return engine;
}

test(
  "on a service from before step hooks a session takes its other hooks, and one with afterStep is not created",
  async () => {
    const engine = await engineWithoutMethods(await newDirectories(), Object.values(STEP_HOOK_METHODS));
    const beforeTool = { decide: () => ({ allow: true as const }) };
    const session = await newSession(engine, { beforeTool });

    await engine.attachHooks(session, { beforeTool });
    const creation = newSession(engine, { afterStep: () => ({ action: "continue" }) });

    await expect(creation).rejects.toMatchObject({ code: "outdated" });
    expect((await engine.list()).items.map((summary) => summary.id)).toEqual([session]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "on a service from before per-server tool lists no session gets a setup that lists a server's tools",
  async () => {
    const newMethods = [TOOL_LIMIT_METHODS.createSessionWithServerTools, TOOL_LIMIT_METHODS.setAgentWithServerTools];
    const engine = await engineWithoutMethods(await newDirectories(), newMethods);
    const listingAgent = { ...AGENT, mcpServers: [{ name: "notes", tools: ["read"], command: "true", args: [] }] };
    const session = await newSession(engine);

    const creation = engine.createSession({ agent: listingAgent, harness: PI_BARE, model: MODEL, workspace });
    await expect(creation).rejects.toMatchObject({ code: "outdated" });
    const replacement = engine.setAgent(session, listingAgent);
    await expect(replacement).rejects.toMatchObject({ code: "outdated" });
    expect((await engine.list()).items.map((summary) => summary.id)).toEqual([session]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "on a service from before visibility nothing is hidden, forked hidden or filtered by it",
  async () => {
    const engine = await engineWithoutMethods(await newDirectories(), Object.values(VISIBILITY_METHODS));
    const session = await newSession(engine);

    const refused = [
      () => engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace, visibility: "hidden" }),
      () => engine.fork(session, undefined, { visibility: "hidden" }),
      () => engine.list({ visibility: "listed" }),
      () => engine.setVisibility(session, "hidden"),
    ];
    for (const call of refused) await expect(call()).rejects.toMatchObject({ code: "outdated" });
    expect((await engine.list()).items.map((summary) => summary.id)).toEqual([session]);
  },
  TURN_TIMEOUT_MS,
);

/** A service whose clock the test can advance, with a connection to it. */
async function serviceWithAdvanceableClock(): Promise<{ directories: Directories; client: ServiceClient }> {
  const directories = await newDirectories();
  const client = await connectService({ ...directories, piCommand: fakePiNativeCommand(), extraModules: [CLOCK_MODULE] });
  return { directories, client };
}

test(
  "a step no client holds the hook for interrupts its turn after the grace period, and the session goes on",
  async () => {
    const { directories, client } = await serviceWithAdvanceableClock();
    const creator = await connect(directories);
    const session = await newSession(creator, { afterStep: () => ({ action: "continue" }) });
    await creator.close();
    const engine = await connect(directories);

    const turn = await send(engine, session, writeFileToolCall("unattended.txt", "written"));
    const query: NextAskInput = { id: session, deciding: [] };
    while ((await client.call(STEP_HOOK_METHODS.nextStep, query)) === null);
    await client.call(ADVANCE_CLOCK_METHOD, { milliseconds: STEP_CLIENT_GRACE_MS });

    expect((await engine.awaitTurn(turn)).status).toBe("interrupted");
    const { items } = await engine.transcript(session);
    expect(items.map((item) => item.type)).toContain("tool_result");
    await engine.attachHooks(session, { afterStep: () => ({ action: "stop" }) });
    const next = await send(engine, session, writeFileToolCall("next.txt", "written"));
    expect((await engine.awaitTurn(next)).status).toBe("completed");
    await client.close();
  },
  TURN_TIMEOUT_MS,
);

test(
  "a step a connected client is still deciding outlasts the grace period",
  async () => {
    const { directories, client } = await serviceWithAdvanceableClock();
    const engine = await connect(directories);
    const asked = Promise.withResolvers<void>();
    const decision = Promise.withResolvers<{ action: "stop" }>();
    const afterStep = () => {
      asked.resolve();
      return decision.promise;
    };
    const session = await newSession(engine, { afterStep });
    const turn = await send(engine, session, writeFileToolCall("slow.txt", "written"));
    await asked.promise;

    // Twice most of the grace period, with a poll of the client in between
    await client.call(ADVANCE_CLOCK_METHOD, { milliseconds: STEP_CLIENT_GRACE_MS * 0.6 });
    await Bun.sleep(NEXT_POLL_MS);
    await client.call(ADVANCE_CLOCK_METHOD, { milliseconds: STEP_CLIENT_GRACE_MS * 0.6 });
    await Bun.sleep(CLIENT_CHECK_WAIT_MS);
    expect((await engine.getSession(session)).status).toBe("running");

    decision.resolve({ action: "stop" });
    expect((await engine.awaitTurn(turn)).status).toBe("completed");
    await client.close();
  },
  TURN_TIMEOUT_MS * 2,
);

/** For the failing registrations: a service that holds no other session. */
const emptyDirectories = await newDirectories();

test.each<[string, RunHooks]>([
  ["onRunEnd", { onRunEnd: () => ({ action: "done" }) }],
  ["onRunEnd with beforeTool", { onRunEnd: () => ({ action: "done" }), beforeTool: { decide: () => ({ allow: true }) } }],
])(
  "a createSession whose registration of %s fails rejects with that failure and leaves no session",
  async (_name, hooks) => {
    const failure = new EngineError("unavailable", "the event stream was refused");
    const engine = await engineRefusingEvents(emptyDirectories, failure);

    await expect(newSession(engine, hooks)).rejects.toBe(failure);

    expect((await engine.list()).items).toEqual([]);
    const storedGates = await readdir(join(emptyDirectories.stateDir, "tool-gates")).catch(() => []);
    expect(storedGates).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);
