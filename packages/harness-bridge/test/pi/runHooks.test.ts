// Run hooks of the Pi engine end to end, on the fake Pi's native mode with throwaway agent and state dirs: onRunEnd
// once per run end with its result and final text and its continue honoured, onUsage once per turn's usage update,
// never an empty context once the open message reported usage, attachHooks taking over on a second connection, hooks
// that throw, and hooks that survive their service being replaced, also many times without an event in between and with
// a run ending before the hook is back. The
// `stop` of both hooks is the conformance kit's (`src/conformance/runHooks.ts`). No process is left after the
// services stop.
import { afterAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readdir, rm } from "node:fs/promises";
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
import { servicePaths } from "../../src/pi/service/paths";
import { RUN_USAGE_METHODS, type RunUsagePoll, type RunUsageReport } from "../../src/pi/service/runUsage";
import {
  askDialog,
  busyUntilAborted,
  FAKE_PI_MODEL,
  fakePiNativeCommand,
  fakePiPrompt,
  failingTurn,
  reply,
  reportUsage,
  streamedText,
  streamedUsage,
  writeFileToolCall,
} from "../support/fakePi";
import { startQuietService } from "../support/quietService";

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
  return (await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace, hooks })).id;
}

function send(engine: Engine, session: SessionId, prompt: string, delivery?: "queue"): Promise<TurnId> {
  return engine.send(session, { message: [{ type: "text", text: prompt }], ...(delivery === undefined ? {} : { delivery }) });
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

/** Records every run end and answers the `index`th with `decisions[index]`, later ones `done`. */
function recordingRunEnds(decisions: RunEndDecision[] = []) {
  const runEnds = new Recording<RunEnd>();
  const onRunEnd = (runEnd: RunEnd): RunEndDecision => {
    const decision = decisions[runEnds.entries.length] ?? { action: "done" };
    runEnds.add(runEnd);
    return decision;
  };
  return { runEnds, onRunEnd };
}

test(
  "onRunEnd is called once per ended run with its result and final text, and continue runs the message",
  async () => {
    const engine = await connect(sharedDirectories);
    const continuation: RunEndDecision = { action: "continue", message: fakePiPrompt(reply("continued")) };
    const { runEnds, onRunEnd } = recordingRunEnds([{ action: "done" }, { action: "done" }, continuation]);
    const session = await newSession(engine, { onRunEnd });

    const answered = await send(engine, session, fakePiPrompt(reply("first answer")));
    const answeredResult = await engine.awaitTurn(answered);
    const silent = await send(engine, session, fakePiPrompt(reply("")));
    const silentResult = await engine.awaitTurn(silent);
    const failed = await send(engine, session, fakePiPrompt(failingTurn("the model broke")));
    const failedResult = await engine.awaitTurn(failed);

    const ends = await runEnds.untilCount(4);
    expect(ends.slice(0, 3)).toEqual([
      { session, turn: answered, result: answeredResult, finalText: "first answer" },
      { session, turn: silent, result: silentResult, finalText: null },
      { session, turn: failed, result: failedResult, finalText: null },
    ]);
    expect(failedResult).toMatchObject({ status: "failed", reason: "error" });
    const continued = ends[3]!;
    expect(continued).toMatchObject({ session, finalText: "continued", result: { status: "completed" } });
    expect(await engine.awaitTurn(continued.turn)).toEqual(continued.result);
    await Bun.sleep(NO_FURTHER_CALL_MS);
    expect(runEnds.entries).toHaveLength(4);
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
    const { report: whileOpen } = await client.call<RunUsagePoll>(RUN_USAGE_METHODS.next, { id: session });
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

/** Resolves once the session's hook alone started the next service and reached it. */
async function hookReachedService(engine: Engine, session: SessionId, stateDir: string): Promise<void> {
  const { socket } = servicePaths(stateDir);
  while (!existsSync(socket)) await Bun.sleep(SOCKET_POLL_MS);
  // Answered after the hook's own call, which was sent first on this connection.
  await engine.getSession(session);
}

/** Stops the service again and again; once this resolves the hook follows its session on the last one. */
async function loseServices(engine: Engine, session: SessionId, stateDir: string): Promise<void> {
  for (let loss = 0; loss < SERVICE_LOSSES; loss++) {
    await hookReachedService(engine, session, stateDir);
    await stopService(stateDir);
  }
  await hookReachedService(engine, session, stateDir);
}

test.each<["onRunEnd" | "beforeTool"]>([["onRunEnd"], ["beforeTool"]])(
  "%s keeps following its session when its service is lost many times without an event in between",
  async (hookName) => {
    const directories = await newDirectories();
    const engine = await connect(directories);
    const calls = new Recording<string>();
    const hooks: Record<typeof hookName, RunHooks> = {
      onRunEnd: { onRunEnd: () => (calls.add("onRunEnd"), { action: "done" }) },
      beforeTool: { beforeTool: { decide: () => (calls.add("beforeTool"), { allow: true }) } },
    };
    const session = await newSession(engine, hooks[hookName]);

    await loseServices(engine, session, directories.stateDir);
    const turn = await send(engine, session, writeFileToolCall(join(directories.stateDir, "written.txt"), "text"));

    await calls.untilCount(1);
    expect((await engine.awaitTurn(turn)).status).toBe("completed");
    expect(calls.entries).toEqual([hookName]);
  },
  TURN_TIMEOUT_MS,
);

/** An engine whose service calls, those of its hooks included, wait from `hold` until `release`. */
async function engineWithHeldCalls(directories: Directories) {
  const client = await connectService({ ...directories, piCommand: fakePiNativeCommand() });
  let released = Promise.resolve();
  let release = (): void => {};
  const holding = Object.assign(Object.create(client) as ServiceClient, {
    call: async <Output>(method: string, input?: unknown): Promise<Output> => {
      await released;
      return client.call<Output>(method, input);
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

test.each<[string, RunHooks]>([
  ["onRunEnd", { onRunEnd: () => ({ action: "done" }) }],
  ["onRunEnd with beforeTool", { onRunEnd: () => ({ action: "done" }), beforeTool: { decide: () => ({ allow: true }) } }],
])(
  "a createSession whose registration of %s fails rejects with that failure and leaves no session",
  async (_name, hooks) => {
    const directories = await newDirectories();
    const failure = new EngineError("unavailable", "the event stream was refused");
    const engine = await engineRefusingEvents(directories, failure);

    await expect(newSession(engine, hooks)).rejects.toBe(failure);

    expect((await engine.list()).items).toEqual([]);
    const storedGates = await readdir(join(directories.stateDir, "tool-gates")).catch(() => []);
    expect(storedGates).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);
