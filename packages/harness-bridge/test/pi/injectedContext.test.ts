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
  type InjectedContext,
  type RunHooks,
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
  fakePiNativeCommand,
  fakePiPrompt,
  reply,
  revealInjectedContext,
  revealPrompt,
  sendCustomMessage,
  streamedText,
  toolCall,
} from "../support/fakePi";
import { connectQuietPi, whileTerminalPiHolds } from "../support/quietService";
import { readEvents as readStream } from "../../src/conformance/subject";
import { createFakeSession, findSessionFile, sendText, waitFor } from "../support/piSessions";

const execFileAsync = promisify(execFile);
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TURN_TIMEOUT_MS = 30_000;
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
  return createFakeSession(engine, { agent: AGENT, workspace });
}

function send(session: SessionId, text: string): Promise<TurnId> {
  return sendText(engine, session, text);
}

/** A session's events read on demand: `until` pulls only as far as it needs, `seen` holds everything pulled. */
function readEvents(session: SessionId) {
  return readStream(engine.events({ session }));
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
  const file = await sessionFileOf(session);
  const { entries } = parseSessionFile(await Bun.file(file).bytes());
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

const sessionFileOf = (session: SessionId) => findSessionFile(agentDir, session);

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
    // Answered only after the injection arrived, which the service judges on arrival.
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

/** The answer at which `heldSettledExtension` aborts Pi's run. */
const ABORT_TEXT = "abort this run";

/**
 * A Pi extension that keeps the end of Pi's first run from the service until an injection arrives, so the injection
 * finds that run over; `<file>.held` tells that the run ended.
 */
const heldSettledExtension = (file: string) => `
import { writeFileSync } from "node:fs";
export default function heldSettled(pi) {
  pi.on("message_end", ({ message }, context) => {
    if (message.role === "assistant" && JSON.stringify(message.content).includes("${ABORT_TEXT}")) context.abort();
  });
  const { receive } = fakePiWire;
  const send = fakePiWire.send.bind(fakePiWire);
  let releaseSettled;
  fakePiWire.send = (line) => {
    const isFirstSettled = releaseSettled === undefined && JSON.parse(line).type === "agent_settled";
    if (!isFirstSettled) return send(line);
    releaseSettled = () => send(line);
    writeFileSync(${JSON.stringify(`${file}.held`)}, "");
  };
  fakePiWire.receive = (line) => {
    if (line.includes(${JSON.stringify(INJECTION.text)}) && releaseSettled !== undefined) {
      releaseSettled();
      releaseSettled = () => {};
    }
    receive(line);
  };
}
`;

test.each([
  {
    ending: "aborted",
    // The custom message ends the assistant message before it
    script: fakePiPrompt(reply(ABORT_TEXT), sendCustomMessage("test.note", "note", { display: false }), busyUntilAborted()),
    status: "interrupted",
    isAgentWoken: false,
  },
  {
    ending: "stopped after a step",
    script: fakePiPrompt(toolCall({ name: "lookup", input: {}, output: "found" }), reply("never said")),
    hooks: { afterStep: () => ({ action: "stop" }) } satisfies RunHooks,
    status: "completed",
    isAgentWoken: true,
  },
  { ending: "ended by itself", script: fakePiPrompt(reply("done")), status: "completed", isAgentWoken: true },
])(
  "an injection that finds the run $ending before the service took that in starts no run of that turn and is stored once",
  async ({ ending, script, hooks, status, isAgentWoken }) => {
    const extension = join(root, `held-settled-${ending.replaceAll(" ", "-")}.ts`);
    await writeFile(extension, heldSettledExtension(extension));
    const agent: AgentDefinition = { ...AGENT, extras: { extensions: [extension] } };
    const session = await createFakeSession(engine, { agent, workspace, hooks });
    const events = readEvents(session);
    try {
      const turn = await send(session, script);
      await waitFor(() => Bun.file(`${extension}.held`).exists());

      await engine.injectContext(session, { ...INJECTION, react: true });
      expect((await engine.awaitTurn(turn)).status).toBe(status);
      await events.until(isInjectedItemAdded);
      if (isAgentWoken) {
        await events.until((event) => event.type === "turn.ended" && event.turn !== turn);
      }
      const later = await send(session, revealInjectedContext());
      expect(await engine.awaitTurn(later)).toMatchObject({ status: "completed" });

      expect(await heldInjectedTexts(session, later)).toEqual([INJECTION.text]);
      const turns = (await fileConversationOf(session)).turns();
      expect(turns).toHaveLength(isAgentWoken ? 3 : 2);
      expect(turns[0]?.id).toBe(turn);
      const items = await storedItems(session);
      expect(items.filter((item) => item.type === "notice")).toEqual([]);
      const answers = items.filter((item) => item.type === "assistant" && item.text.includes(INJECTION.text));
      expect(answers.some((item) => item.turn === turn)).toBe(false);
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

/**
 * A Pi extension that tells of every injection reaching Pi by the file `<file>.arrived` and hands it on once
 * `<file>.released` exists.
 */
const heldInjectionExtension = (file: string) => `
import { existsSync, writeFileSync } from "node:fs";
export default function heldInjection() {
  const { receive } = fakePiWire;
  fakePiWire.receive = (line) => {
    if (!line.includes(${JSON.stringify(INJECTION.text)})) return receive(line);
    writeFileSync(${JSON.stringify(`${file}.arrived`)}, "");
    const handOn = () => (existsSync(${JSON.stringify(`${file}.released`)}) ? receive(line) : setTimeout(handOn, 10));
    handOn();
  };
}
`;

test(
  "an interrupt keeps every injection an ended turn left unread, also behind a keyed one still being delivered",
  async () => {
    const extension = join(root, "held-injection.ts");
    const [arrived, released] = [`${extension}.arrived`, `${extension}.released`];
    await writeFile(extension, heldInjectionExtension(extension));
    await writeFile(released, "");
    const agent: AgentDefinition = { ...AGENT, extras: { extensions: [extension] } };
    const session = await createFakeSession(engine, { agent, workspace });
    const events = readEvents(session);
    try {
      const turn = await send(session, busyUntilAborted());
      await events.until((event) => event.type === "turn.started" && event.turn === turn);
      const longWork = fakePiPrompt(streamedText(["on", " it"], { pauseMs: 1_000 }));
      const keyedInjection: InjectedContext = { ...INJECTION, text: `${INJECTION.text}${longWork}`, react: true, key: "unread-at-exit" };
      const keyed = engine.injectContext(session, keyedInjection);
      await waitFor(() => Bun.file(arrived).exists());
      await engine.injectContext(session, { ...INJECTION, react: true });

      await Promise.all([rm(arrived), rm(released)]);
      await execFileAsync("pkill", ["-KILL", "-f", session]);
      await engine.awaitTurn(turn);
      // The keyed one's own turn is starting, still without its injection
      await waitFor(() => Bun.file(arrived).exists());
      const interrupted = engine.interrupt(session);
      // Answered only after the interrupt arrived
      await engine.getSession(session);
      await writeFile(released, "");
      await interrupted;

      await keyed;
      await events.until(() => events.seen.filter(isInjectedItemAdded).length === 2);

      const laterTurn = await send(session, revealInjectedContext());
      await events.until((event) => event.type === "turn.ended" && event.turn === laterTurn);
      const endings = events.seen.flatMap((event) => (event.type === "turn.ended" ? [event.result.status] : []));
      // The killed turn, the keyed injection's own one and the later one
      expect(endings).toEqual(["failed", "interrupted", "completed"]);
    } finally {
      await events.close();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "an idle injection with react false on a session a terminal Pi holds rejects open_elsewhere and leaves its file",
  async () => {
    const session = await newSession();
    const file = await sessionFileOf(session);
    const bytesBefore = await readFile(file);

    await whileTerminalPiHolds({ file: file, workspace, stateDir }, async () => {
      const refusal = await engine.injectContext(session, INJECTION).catch((error: unknown) => error);
      expect(refusal).toBeInstanceOf(EngineError);
      expect(refusal).toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
    });

    expect(await readFile(file)).toEqual(bytesBefore);
    expect(injectedItemsOf(await storedItems(session))).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);
