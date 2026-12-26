// Injected context on the Pi engine end to end, on the fake Pi's native mode with throwaway agent and state dirs: an
// injection with `react: true` on an idle session starts a turn opened by it, stored as announced; one sent while an
// interrupt is on its way, or that arrives while one stops the turn, starts no turn and reaches the agent with the next
// turn once; an idle injection on a session an orphaned stand-in for a terminal Pi holds is refused open_elsewhere. With
// a `key`, a call repeated after the service was killed gives the injection once, whether the agent had read it or not,
// also when the conversation was rewound past it. The rest is covered by the conformance suite.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, open, readFile, rm, writeFile } from "node:fs/promises";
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

import { connectService, stopService } from "../../src/pi/client";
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
  streamedText,
} from "../support/fakePi";
import { connectQuietPi, whileTerminalPiHolds } from "../support/quietService";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TURN_TIMEOUT_MS = 30_000;
const PROCESS_POLL_INTERVAL_MS = 50;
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
  engine = await connectQuietPi({ agentDir, stateDir });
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

/** Kills the service as a crash would and connects `engine` to a new one. */
async function replaceKilledService(): Promise<void> {
  const connection = await connectService({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
  const servicePid = connection.service.pid;
  await connection.close();
  process.kill(servicePid, "SIGKILL");
  await waitFor(async () => (await readFile(`/proc/${servicePid}/cmdline`, "utf8").catch(() => "")) === "");
  await engine.close();
  engine = await connectQuietPi({ agentDir, stateDir });
}

async function sessionFileOf(session: SessionId): Promise<string> {
  const [file] = await Array.fromAsync(new Bun.Glob(`sessions/**/*_${session}.jsonl`).scan({ cwd: agentDir, absolute: true }));
  return file!;
}

/** How many entries of the session's file, on whichever branch, hold an injection with `key`. */
async function storedCountOf(session: SessionId, key: string): Promise<number> {
  const { entries } = parseSessionFile(await readFile(await sessionFileOf(session)));
  const isKeyed = (details: unknown) => (details as { key?: string } | undefined)?.key === key;
  return entries.filter((entry) => entry.type === "custom_message" && isKeyed(entry.details)).length;
}

test(
  "a keyed injection the agent had not read when the service was killed is given once by the repeated call",
  async () => {
    const session = await newSession();
    const injection: InjectedContext = { ...INJECTION, key: "unread-at-crash" };
    const turn = await send(session, busyUntilAborted());
    const cutOff = engine.injectContext(session, injection).catch((error: unknown) => error);
    await engine.getSession(session);
    // Answered once Pi queued it; lost with the service, having no key.
    await engine.injectContext(session, { ...INJECTION, text: "without a key" });
    await replaceKilledService();

    expect(await cutOff).toMatchObject({ code: "unavailable" });
    expect(await storedCountOf(session, "unread-at-crash")).toBe(0);
    expect(await engine.injectContext(session, injection)).toEqual({ into: "idle" });
    expect(await engine.injectContext(session, injection)).toEqual({ into: "held" });

    await expectKeptForNextTurn(session, turn, injection);
    expect(await storedCountOf(session, "unread-at-crash")).toBe(1);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a keyed injection the conversation held when the service was killed is not added again, also once rewound past",
  async () => {
    const session = await newSession();
    const injection: InjectedContext = { ...INJECTION, key: "held-at-crash" };
    const firstTurn = await send(session, "first");
    expect(await engine.awaitTurn(firstTurn)).toMatchObject({ status: "completed" });
    expect(await engine.awaitTurn(await send(session, "second"))).toMatchObject({ status: "completed" });
    expect(await engine.injectContext(session, injection)).toEqual({ into: "idle" });

    await replaceKilledService();
    expect(await engine.injectContext(session, injection)).toEqual({ into: "held" });

    const checkpoint = (await engine.checkpoints(session)).find((candidate) => candidate.turn === firstTurn)!;
    await engine.rewind(session, checkpoint.id, { restoreFiles: false });
    expect(injectedItemsOf(await storedItems(session))).toEqual([]);
    await replaceKilledService();
    expect(await engine.injectContext(session, { ...injection, react: true })).toEqual({ into: "held" });

    expect(await storedCountOf(session, "held-at-crash")).toBe(1);
    expect(injectedItemsOf(await storedItems(session))).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a keyed injection that starts a turn answers once it is stored, also when the turn is interrupted at its start",
  async () => {
    const session = await newSession();
    const injection: InjectedContext = { ...INJECTION, react: true, key: "interrupted-start" };

    const injected = engine.injectContext(session, injection);
    await engine.interrupt(session);
    expect(["started", "idle"]).toContain((await injected).into);

    expect(await storedCountOf(session, "interrupted-start")).toBe(1);
    expect(await engine.injectContext(session, injection)).toEqual({ into: "held" });
  },
  TURN_TIMEOUT_MS,
);

test(
  "a keyed injection on a session a terminal Pi holds rejects open_elsewhere; repeated once that Pi is gone it is added",
  async () => {
    const session = await newSession();
    const injection: InjectedContext = { ...INJECTION, text: revealPrompt(), react: true, key: "held-elsewhere" };

    await whileTerminalPiHolds({ file: await sessionFileOf(session), workspace, stateDir }, async () => {
      for (const react of [true, false]) {
        const refusal = await engine.injectContext(session, { ...injection, react }).catch((error: unknown) => error);
        expect(refusal).toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
      }
    });

    expect((await engine.injectContext(session, injection)).into).toBe("started");
    expect(await storedCountOf(session, "held-elsewhere")).toBe(1);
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

/** A Pi extension that hands Pi every injection late, so one stays on its way long enough to be interrupted. */
const SLOW_INJECTION_EXTENSION = `
export default function slowInjection() {
  const receive = fakePiWire.receive;
  fakePiWire.receive = (line) => {
    if (!line.includes(${JSON.stringify(INJECTION.text)})) return receive(line);
    setTimeout(() => receive(line), 500);
  };
}
`;

test(
  "an interrupt keeps every injection an ended turn left unread, also behind a keyed one still being delivered",
  async () => {
    const extension = join(root, "slow-injection.ts");
    await writeFile(extension, SLOW_INJECTION_EXTENSION);
    const agent: AgentDefinition = { ...AGENT, extras: { extensions: [extension] } };
    const session = (await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace })).id;
    const events = readEvents(session);
    try {
      const turn = await send(session, busyUntilAborted());
      await events.until((event) => event.type === "turn.started" && event.turn === turn);
      const keyed = engine.injectContext(session, { ...INJECTION, react: true, key: "unread-at-exit" });
      // Twice what the keyed one may read, so that it is the first one steered
      await engine.getSession(session);
      await engine.getSession(session);
      await engine.injectContext(session, { ...INJECTION, react: true });

      await execFileAsync("pkill", ["-KILL", "-f", session]);
      // By then the keyed one's own turn is starting, still without its injection
      await engine.awaitTurn(turn);
      await engine.interrupt(session);

      await keyed;
      await events.until(() => events.seen.filter(isInjectedItemAdded).length === 2);

      const laterTurn = await send(session, revealInjectedContext());
      await events.until((event) => event.type === "turn.ended" && event.turn === laterTurn);
      const answeredTurns = events.seen.flatMap((event) =>
        event.type === "item.added" && event.item.type === "assistant" ? [event.item.turn] : [],
      );
      expect(answeredTurns).toEqual([laterTurn]);
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

async function waitFor(condition: () => Promise<boolean>): Promise<void> {
  while (!(await condition())) await Bun.sleep(PROCESS_POLL_INTERVAL_MS);
}

test(
  "an idle injection with react false on a session a terminal Pi holds rejects open_elsewhere and leaves its file",
  async () => {
    const session = await newSession();
    const [file] = await Array.fromAsync(new Bun.Glob(`sessions/**/*_${session}.jsonl`).scan({ cwd: agentDir, absolute: true }));
    const bytesBefore = await readFile(file!);

    await whileTerminalPiHolds({ file: file!, workspace, stateDir }, async () => {
      const refusal = await engine.injectContext(session, INJECTION).catch((error: unknown) => error);
      expect(refusal).toBeInstanceOf(EngineError);
      expect(refusal).toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
    });

    expect(await readFile(file!)).toEqual(bytesBefore);
    expect(injectedItemsOf(await storedItems(session))).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);
