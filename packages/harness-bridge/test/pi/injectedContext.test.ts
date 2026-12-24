// Injected context on the Pi engine end to end, on the fake Pi's native mode with throwaway agent and state dirs: an
// injection into a running turn read in it; on an idle session `react: false` adds one item without a turn and a
// later turn's agent holds it, `react: true` starts a turn opened by it; an injection an interrupt overtakes, or that
// arrives while one stops the turn, starts no turn, is in the transcript once and reaches the agent with the next turn once; an idle injection on a session an
// orphaned stand-in for a terminal Pi holds is refused open_elsewhere; no process left after the service stops.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, open, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import {
  EngineError,
  type AgentDefinition,
  type Engine,
  type EngineEvent,
  type HarnessId,
  type InjectedContext,
  type ModelId,
  type SessionId,
  type TranscriptItem,
  type TurnId,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import { decodeTurnId } from "../../src/pi/ids";
import { activeBranch, parseSessionFile } from "../../src/pi/sessionFile";
import { readConversation, type Conversation } from "../../src/pi/transcriptItems";
import {
  busyUntilAborted,
  FAKE_PI_MODEL,
  fakePiNativeCommand,
  fakePiPrompt,
  revealInjectedContext,
  revealPrompt,
  revealSteer,
  streamedText,
} from "../support/fakePi";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TURN_TIMEOUT_MS = 30_000;
const PROCESS_POLL_INTERVAL_MS = 50;
/** What the stand-in for a terminal Pi runs: nothing, until it is killed. */
const STAND_IN_CODE = "setInterval(() => {}, 1000)";
const INJECTION: InjectedContext = {
  text: "the build finished green",
  summary: "Build finished",
  outcome: "success",
  source: { kind: "process", name: "build" },
  react: false,
};

let root: string;
let agentDir: string;
let stateDir: string;
let workspace: string;
let engine: Engine;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-injected-context-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  workspace = join(root, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

async function newSession(): Promise<SessionId> {
  return (await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace })).id;
}

function send(session: SessionId, text: string): Promise<TurnId> {
  return engine.send(session, { message: [{ type: "text", text }] });
}

/** A session's events read on demand: `until` pulls only as far as it needs, `seen` holds everything pulled. */
function readEvents(session: SessionId) {
  const iterator = engine.events({ session })[Symbol.asyncIterator]();
  const seen: EngineEvent[] = [];
  return {
    seen,
    async until(isWanted: (event: EngineEvent) => boolean): Promise<EngineEvent> {
      const earlier = seen.find(isWanted);
      if (earlier !== undefined) return earlier;
      while (true) {
        const step = await iterator.next();
        if (step.done) throw new Error(`The events ended early: ${JSON.stringify(seen)}`);
        seen.push(step.value);
        if (isWanted(step.value)) return step.value;
      }
    },
    close: async () => void (await iterator.return?.()),
  };
}

const isInjectedItemAdded = (event: EngineEvent) => event.type === "item.added" && event.item.type === "context_injected";
const startedTurnsOf = (events: EngineEvent[]) =>
  events.flatMap((event) => (event.type === "turn.started" ? [event.turn] : []));

async function storedItems(session: SessionId): Promise<TranscriptItem[]> {
  return (await engine.transcript(session)).items;
}

function injectedItemsOf(items: TranscriptItem[]): TranscriptItem[] {
  return items.filter((item) => item.type === "context_injected");
}

async function assistantTextOf(session: SessionId, turn: TurnId): Promise<string> {
  const items = await storedItems(session);
  return items.flatMap((item) => (item.turn === turn && item.type === "assistant" ? [item.text] : [])).join("\n");
}

/** The session's conversation as its file alone gives it, as once its process is gone. */
async function fileConversationOf(session: SessionId): Promise<Conversation> {
  const [file] = await Array.fromAsync(new Bun.Glob(`sessions/**/*_${session}.jsonl`).scan({ cwd: agentDir, absolute: true }));
  const { entries } = parseSessionFile(await Bun.file(file!).bytes());
  return readConversation(session, activeBranch(entries));
}

/** The injected texts the agent of a `revealInjectedContext` turn held. */
async function heldInjectedTexts(session: SessionId, turn: TurnId): Promise<string[]> {
  return JSON.parse(await assistantTextOf(session, turn)) as string[];
}

test(
  "an injection into a running turn answers that turn and is read by its agent in it",
  async () => {
    const session = await newSession();
    const turn = await send(session, revealSteer());

    expect(await engine.injectContext(session, INJECTION)).toEqual({ into: "running", turn });
    expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });

    expect(await assistantTextOf(session, turn)).toContain(INJECTION.text);
    expect(injectedItemsOf(await storedItems(session))).toMatchObject([{ ...INJECTION, turn }]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "on an idle session react false adds one item without a turn, and a later turn's agent holds its text",
  async () => {
    const session = await newSession();
    const events = readEvents(session);
    try {
      expect(await engine.injectContext(session, INJECTION)).toEqual({ into: "idle" });
      expect(injectedItemsOf(await storedItems(session))).toMatchObject([INJECTION]);
      expect((await engine.getSession(session)).status).toBe("idle");

      const laterTurn = await send(session, revealInjectedContext());
      expect(await engine.awaitTurn(laterTurn)).toMatchObject({ status: "completed" });
      await events.until((event) => event.type === "turn.ended" && event.turn === laterTurn);

      expect(startedTurnsOf(events.seen)).toEqual([laterTurn]);
      expect(events.seen.filter(isInjectedItemAdded)).toHaveLength(1);
      expect(await heldInjectedTexts(session, laterTurn)).toEqual([INJECTION.text]);
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "on an idle session react true starts a turn opened by the injection, with no user message",
  async () => {
    const session = await newSession();
    const injection: InjectedContext = { ...INJECTION, text: revealPrompt(), react: true };

    const result = await engine.injectContext(session, injection);
    expect(result.into).toBe("started");
    const turn = (result as Extract<typeof result, { into: "started" }>).turn;
    expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });

    const items = await storedItems(session);
    expect(items.filter((item) => item.turn === turn).map((item) => item.type)).toEqual(["context_injected", "assistant"]);
    expect(items.filter((item) => item.type === "user")).toEqual([]);
    expect(await assistantTextOf(session, turn)).toBe(injection.text);

    const stored = await fileConversationOf(session);
    expect(stored.items).toEqual(items);
    expect(stored.turns()).toEqual([{ id: turn, key: decodeTurnId(turn).key, result: await engine.awaitTurn(turn) }]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "an injection an interrupt overtakes starts no turn, is stored once and reaches the next turn's agent once",
  async () => {
    const session = await newSession();
    const events = readEvents(session);
    try {
      const turn = await send(session, busyUntilAborted());
      // `react: true` too: no turn starts right after a stop.
      const injection: InjectedContext = { ...INJECTION, react: true };
      expect(await engine.injectContext(session, injection)).toEqual({ into: "running", turn });

      await engine.interrupt(session);
      expect(await engine.awaitTurn(turn)).toEqual({ status: "interrupted" });
      await events.until(isInjectedItemAdded);
      expect((await engine.getSession(session)).status).toBe("idle");

      const laterTurn = await send(session, revealInjectedContext());
      expect(await engine.awaitTurn(laterTurn)).toMatchObject({ status: "completed" });
      await events.until((event) => event.type === "turn.ended" && event.turn === laterTurn);

      expect(startedTurnsOf(events.seen)).toEqual([turn, laterTurn]);
      expect(events.seen.filter(isInjectedItemAdded)).toHaveLength(1);
      expect(injectedItemsOf(await storedItems(session))).toMatchObject([{ ...injection, turn }]);
      expect(await heldInjectedTexts(session, laterTurn)).toEqual([injection.text]);
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "an injection sent while an interrupt is on its way starts no turn and reaches the next turn's agent once",
  async () => {
    const session = await newSession();
    const events = readEvents(session);
    try {
      const settledRelease = join(root, "settled-release");
      const turn = await send(session, busyUntilAborted({ settledHeldBy: settledRelease }));
      await events.until((event) => event.type === "turn.started" && event.turn === turn);
      const injection: InjectedContext = { ...INJECTION, react: true };

      const interrupted = engine.interrupt(session);
      const injected = engine.injectContext(session, injection);
      // Answered only after the injection arrived. The interrupted turn cannot end before that, also when a busy
      // machine pauses this process between the two requests: an injection after its end rightly starts a turn.
      await engine.getSession(session);
      await writeFile(settledRelease, "");
      await interrupted;
      const result = await injected;
      expect(["running", "idle"]).toContain(result.into);
      expect(await engine.awaitTurn(turn)).toEqual({ status: "interrupted" });
      await events.until(isInjectedItemAdded);

      const laterTurn = await send(session, revealInjectedContext());
      expect(await engine.awaitTurn(laterTurn)).toMatchObject({ status: "completed" });
      await events.until((event) => event.type === "turn.ended" && event.turn === laterTurn);

      expect(startedTurnsOf(events.seen)).toEqual([turn, laterTurn]);
      expect(injectedItemsOf(await storedItems(session))).toHaveLength(1);
      expect(await heldInjectedTexts(session, laterTurn)).toEqual([injection.text]);
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

/** A turn an interrupt stopped: its Pi is idle, but the service takes it for running until `settledRelease` exists. */
async function turnBeingStopped(session: SessionId) {
  const settledRelease = join(root, `settled-${session}`);
  const turn = await send(session, busyUntilAborted({ settledHeldBy: settledRelease }));
  const interrupted = engine.interrupt(session);
  await waitFor(() => Bun.file(`${settledRelease}.asked`).exists());
  return { turn, interrupted, settledRelease };
}

/** The injection started no turn, and the next turn's agent holds it once. */
async function expectKeptForNextTurn(session: SessionId, stoppedTurn: TurnId, injection: InjectedContext): Promise<void> {
  const laterTurn = await send(session, revealInjectedContext());
  expect(await engine.awaitTurn(laterTurn)).toMatchObject({ status: "completed" });
  expect(await heldInjectedTexts(session, laterTurn)).toEqual([injection.text]);
  expect((await fileConversationOf(session)).turns().map((turn) => turn.id)).toEqual([stoppedTurn, laterTurn]);
}

test(
  "an injection that arrives when the interrupted run ended but its turn did not starts no run in that turn",
  async () => {
    const session = await newSession();
    const { turn, interrupted, settledRelease } = await turnBeingStopped(session);
    // A run it started would still be going when the service looks whether the turn ended.
    const text = fakePiPrompt(streamedText(["on", " it"], { pauseMs: 200 }));
    const injection: InjectedContext = { ...INJECTION, text, react: true };

    const injected = engine.injectContext(session, injection);
    // Twice what the injection may read: the second starts once the first is done, so the injection had its turn.
    await engine.getSession(session);
    await engine.getSession(session);
    await writeFile(settledRelease, "");
    await interrupted;

    expect(await engine.awaitTurn(turn)).toEqual({ status: "interrupted" });
    expect(await injected).toEqual({ into: "idle" });
    await expectKeptForNextTurn(session, turn, injection);
  },
  TURN_TIMEOUT_MS,
);

test(
  "an injection that arrives after an interrupt starts no turn when a slow read lets the stopped turn end first",
  async () => {
    const session = await newSession();
    const { turn, interrupted, settledRelease } = await turnBeingStopped(session);
    const injection: InjectedContext = { ...INJECTION, react: true };
    // Every read of a session reads its marks; from a FIFO the read waits until the writer closes it.
    const marksFile = join(stateDir, "marks.json");
    await execFileAsync("mkfifo", [marksFile]);

    const injected = engine.injectContext(session, injection);
    await writeFile(settledRelease, "");
    const marksWriter = await open(marksFile, "w");
    await rm(marksFile);
    await waitFor(async () => (await engine.getSession(session)).status === "idle");
    await marksWriter.write("{}");
    await marksWriter.close();
    await interrupted;

    expect(await engine.awaitTurn(turn)).toEqual({ status: "interrupted" });
    expect(await injected).toEqual({ into: "idle" });
    await expectKeptForNextTurn(session, turn, injection);
  },
  TURN_TIMEOUT_MS,
);

/** Runs `action` while an orphaned stand-in for a terminal Pi holds the session file `file` by argv. */
async function whileTerminalPiHolds(file: string, action: () => Promise<void>): Promise<void> {
  const standInDirectory = await mkdtemp(join(root, "stand-in-"));
  const piProgram = join(standInDirectory, "pi");
  await symlink(process.execPath, piProgram);
  // Started through a shell that exits at once: the stand-in is no descendant of this test or the service.
  const { stdout } = await execFileAsync(
    "sh",
    ["-c", '"$@" </dev/null >/dev/null 2>&1 & echo $!', "sh", piProgram, "-e", STAND_IN_CODE, "--session", file],
    { cwd: workspace },
  );
  const standInPid = Number(stdout.trim());
  try {
    await waitFor(async () => !(await isGone(standInPid)));
    await action();
  } finally {
    process.kill(standInPid, "SIGKILL");
  }
  await waitFor(() => isGone(standInPid));
}

async function waitFor(condition: () => Promise<boolean>): Promise<void> {
  while (!(await condition())) await Bun.sleep(PROCESS_POLL_INTERVAL_MS);
}

async function isGone(pid: number): Promise<boolean> {
  return (await readFile(`/proc/${pid}/cmdline`, "utf8").catch(() => "")) === "";
}

test(
  "an idle injection with react false on a session a terminal Pi holds rejects open_elsewhere and leaves its file",
  async () => {
    const session = await newSession();
    const [file] = await Array.fromAsync(new Bun.Glob(`sessions/**/*_${session}.jsonl`).scan({ cwd: agentDir, absolute: true }));
    const bytesBefore = await readFile(file!);

    await whileTerminalPiHolds(file!, async () => {
      const refusal = await engine.injectContext(session, INJECTION).catch((error: unknown) => error);
      expect(refusal).toBeInstanceOf(EngineError);
      expect(refusal).toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
    });

    expect(await readFile(file!)).toEqual(bytesBefore);
    expect(injectedItemsOf(await storedItems(session))).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);

test("after stopService no process of the test is left", async () => {
  await stopService(stateDir);
  const { stdout } = await execFileAsync("pgrep", ["-f", root]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  expect(stdout.split("\n").filter((line) => line !== "")).toEqual([]);
});
