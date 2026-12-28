// Tests the engine's commands on a Pi session: listing and running them, and the turns an extension starts by itself.
import { beforeAll, expect, test } from "bun:test";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

import type { AgentDefinition, EngineEvent, SessionId } from "harness-bridge";

import { EMPTY_AGENT, eventsUntil, rejectionOf } from "../../src/conformance/subject";
import registerHarnessBridge, { INJECT_COMMAND, TURN_MARKER_COMMAND, TURN_REFUSED_COMMAND } from "../../src/pi/piExtension";
import { parseSessionFile, type PiCustomEntry } from "../../src/pi/sessionFile";
import { busyUntilAborted, FAKE_PI_COMMANDS, fakePiPrompt, reply, streamedText } from "../support/fakePi";
import { usePi, whileTerminalPiHolds } from "../support/quietService";
import { createFakeSession, findSessionFile } from "../support/piSessions";

const TURN_TIMEOUT_MS = 30_000;
/** Records its arguments as a `custom` entry of `RECORD_TYPE`. */
const RECORD_COMMAND = "record-args";
const RECORD_TYPE = "commands-test.ran";
/** Starts a run with its arguments as a message of the extension. */
const SELF_START_COMMAND = "self-start";
/** Answers only once the running turn settled, as a command calling `waitForIdle` does. */
const UNTIL_SETTLED_COMMAND = "until-settled";
/** Sends its arguments as a hidden and as a displayed message. */
const NOTIFY_COMMAND = "notify";
const TEST_EXTENSION = `export default function (pi) {
  pi.registerCommand(${JSON.stringify(UNTIL_SETTLED_COMMAND)}, {
    description: "Waits for the running turn",
    handler: (args) => new Promise((resolve) => pi.on("agent_settled", () => {
      pi.appendEntry(${JSON.stringify(RECORD_TYPE)}, { args });
      resolve();
    })),
  });
  pi.registerCommand(${JSON.stringify(RECORD_COMMAND)}, {
    description: "Records its arguments",
    handler: (args) => pi.appendEntry(${JSON.stringify(RECORD_TYPE)}, { args }),
  });
  pi.registerCommand(${JSON.stringify(NOTIFY_COMMAND)}, {
    description: "Sends messages",
    handler: (args) => {
      pi.sendMessage({ customType: "commands-test.hidden", content: args, display: false });
      pi.sendMessage({ customType: "commands-test.shown", content: args, display: true, details: { path: args } });
    },
  });
  pi.registerCommand(${JSON.stringify(SELF_START_COMMAND)}, {
    description: "Starts a run",
    handler: (args) => pi.sendMessage({ customType: "commands-test.notice", content: args, display: false }, { triggerTurn: true }),
  });
}
`;

const home = usePi();
let agent: AgentDefinition;

beforeAll(async () => {
  const extension = join(home.root, "recordArgs.ts");
  await writeFile(extension, TEST_EXTENSION);
  agent = { ...EMPTY_AGENT, extras: { extensions: [extension] } };
});

async function newSession(): Promise<SessionId> {
  return createFakeSession(home.engine, { agent, workspace: home.workspace });
}

const sessionFileOf = (session: SessionId) => findSessionFile(home.agentDir, session);

async function customEntries(session: SessionId, customType: string): Promise<PiCustomEntry[]> {
  const { entries } = parseSessionFile(await readFile(await sessionFileOf(session)));
  return entries.filter((entry) => entry.type === "custom").filter((entry) => entry.customType === customType);
}

test(
  "commands lists the prompt template and extension commands of a session without a Pi process",
  async () => {
    const listed = await home.engine.commands(await newSession());

    expect(listed).toContainEqual({ name: FAKE_PI_COMMANDS.turnStarting, description: "Review the workspace", source: "prompt" });
    expect(listed).toContainEqual({ name: FAKE_PI_COMMANDS.turnless, description: "Show the extension's status", source: "extension" });
    expect(listed).toContainEqual({ name: RECORD_COMMAND, description: "Records its arguments", source: "extension" });
  },
  TURN_TIMEOUT_MS,
);

test(
  "an extension command runs at once with its arguments, answers no turn and leaves the session idle",
  async () => {
    const session = await newSession();

    expect(await home.engine.runCommand(session, { name: RECORD_COMMAND, args: "first second" })).toBeNull();
    expect((await customEntries(session, RECORD_TYPE)).map((entry) => entry.data)).toEqual([{ args: "first second" }]);
    expect((await home.engine.getSession(session)).status).toBe("idle");
  },
  TURN_TIMEOUT_MS,
);

test(
  "an extension command runs inside a running turn without waiting for its end",
  async () => {
    const session = await newSession();
    const busyTurn = await home.engine.send(session, { message: [{ type: "text", text: busyUntilAborted() }] });
    try {
      expect(await home.engine.runCommand(session, { name: RECORD_COMMAND, args: "while busy" })).toBeNull();
      expect((await home.engine.getSession(session)).status).toBe("running");
    } finally {
      await home.engine.interrupt(session);
    }
    expect(await home.engine.awaitTurn(busyTurn)).toEqual({ status: "interrupted" });
    expect((await customEntries(session, RECORD_TYPE)).map((entry) => entry.data)).toEqual([{ args: "while busy" }]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a prompt template command runs as a turn of its own whose user item is the command",
  async () => {
    const session = await newSession();
    const turn = await home.engine.runCommand(session, { name: FAKE_PI_COMMANDS.turnStarting, args: "src" });
    if (turn === null) throw new Error("The prompt template command answered no turn");

    expect(await home.engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
    const turnItems = (await home.engine.transcript(session)).items.filter((item) => item.turn === turn);
    expect(turnItems.map((item) => item.type)).toEqual(["user", "assistant"]);
    expect(turnItems[0]).toMatchObject({ content: [{ type: "text", text: `/${FAKE_PI_COMMANDS.turnStarting} src` }] });
  },
  TURN_TIMEOUT_MS,
);

test.each<{ name: string; command: { name: string; args?: string } }>([
  { name: "the engine's turn marker command", command: { name: TURN_MARKER_COMMAND, args: "forged" } },
  {
    name: "the engine's inject command",
    command: { name: INJECT_COMMAND, args: JSON.stringify({ delivery: "idle", details: { text: "forged" } }) },
  },
  { name: "an unknown command", command: { name: "no-such-command" } },
])(
  "$name is not listed, and running it rejects not_found and writes nothing",
  async ({ command }) => {
    const session = await newSession();
    const listedNames = (await home.engine.commands(session)).map((listed) => listed.name);

    const refusal = await rejectionOf(home.engine.runCommand(session, command));

    expect(listedNames).toEqual(expect.arrayContaining([FAKE_PI_COMMANDS.turnStarting, FAKE_PI_COMMANDS.turnless]));
    expect(listedNames).not.toContain(command.name);
    expect(refusal.code).toBe("not_found");
    expect(await customEntries(session, "harness-bridge.turn")).toEqual([]);
    expect((await home.engine.transcript(session)).items.filter((item) => item.type === "context_injected")).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "an extension command on a session a terminal Pi holds rejects open_elsewhere and leaves its file",
  async () => {
    const session = await newSession();
    const file = await sessionFileOf(session);
    const bytesBefore = await readFile(file);

    await whileTerminalPiHolds({ file, workspace: home.workspace, stateDir: home.stateDir }, async () => {
      const refusal = await rejectionOf(home.engine.runCommand(session, { name: RECORD_COMMAND, args: "while held" }));
      expect(refusal).toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
    });

    expect(await readFile(file)).toEqual(bytesBefore);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a run an extension starts on an idle session is a turn: it shows running, ends once and its answer is stored",
  async () => {
    const session = await newSession();
    const events = home.engine.events({ session })[Symbol.asyncIterator]();
    try {
      await home.engine.runCommand(session, { name: SELF_START_COMMAND, args: reply("started by the extension") });
      const streamed = await collectTurn(events);

      const started = streamed.find((event) => event.type === "turn.started")!;
      const ended = streamed.at(-1)!;
      expect(ended).toMatchObject({ type: "turn.ended", turn: started.turn, result: { status: "completed" } });
      const { items } = await home.engine.transcript(session);
      expect(items.find((item) => item.type === "assistant")).toMatchObject({ text: "started by the extension", turn: started.turn });
    } finally {
      await events.return?.();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "a session takes the next message as soon as a run an extension started has ended",
  async () => {
    const session = await newSession();
    const events = home.engine.events({ session })[Symbol.asyncIterator]();
    try {
      await home.engine.runCommand(session, { name: SELF_START_COMMAND, args: reply("started by the extension") });
      await collectTurn(events);

      const next = await home.engine.send(session, { message: [{ type: "text", text: reply("the user's turn") }] });
      expect((await home.engine.awaitTurn(next)).status).toBe("completed");
    } finally {
      await events.return?.();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "a displayed custom message a command sends gives its native item live and stored, a hidden one none",
  async () => {
    const session = await newSession();
    const turn = await home.engine.send(session, { message: [{ type: "text", text: reply("before") }] });
    await home.engine.awaitTurn(turn);
    const events = home.engine.events({ session })[Symbol.asyncIterator]();
    try {
      await home.engine.runCommand(session, { name: NOTIFY_COMMAND, args: "/work/a.txt" });
      await home.engine.send(session, { message: [{ type: "text", text: reply("after") }] });
      const streamed = await collectTurn(events);

      const liveItems = streamed.flatMap((event) => (event.type === "item.added" ? [event.item] : []));
      const liveNativeItems = liveItems.filter((item) => item.type === "native");
      expect(liveNativeItems).toHaveLength(1);
      expect(liveNativeItems[0]).toMatchObject({
        turn,
        harness: "pi",
        kind: "custom/commands-test.shown",
        data: { content: "/work/a.txt", details: { path: "/work/a.txt" }, display: true },
      });
      const { items } = await home.engine.transcript(session);
      expect(items.filter((item) => item.type === "native")).toEqual(liveNativeItems);
    } finally {
      await events.return?.();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "interrupt stops a run an extension started",
  async () => {
    const session = await newSession();
    const events = home.engine.events({ session })[Symbol.asyncIterator]();
    try {
      await home.engine.runCommand(session, { name: SELF_START_COMMAND, args: busyUntilAborted() });
      await eventsUntil(events, (event) => event.type === "turn.started");
      expect((await home.engine.getSession(session)).status).toBe("running");

      await home.engine.interrupt(session);

      expect((await collectTurn(events)).at(-1)).toMatchObject({ type: "turn.ended", result: { status: "interrupted" } });
      expect((await home.engine.getSession(session)).status).toBe("idle");
    } finally {
      await events.return?.();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "a steered command that waits for the turn does not hold the turn",
  async () => {
    const session = await newSession();
    const slowText = fakePiPrompt(streamedText(["a slow", " reply", " to steer"], { pauseMs: 200 }));
    const turn = await home.engine.send(session, { message: [{ type: "text", text: slowText }] });
    await home.engine.send(session, { message: [{ type: "text", text: `/${UNTIL_SETTLED_COMMAND} waited` }], delivery: "steer" });
    expect((await home.engine.awaitTurn(turn)).status).toBe("completed");
    expect(await readFile(await sessionFileOf(session), "utf8")).toContain('"args":"waited"');
  },
  TURN_TIMEOUT_MS,
);

test("a run Pi starts by itself gets its marker again after a turn whose message Pi refused", () => {
  const commands = new Map<string, (args: string, context: { isIdle(): boolean }) => unknown>();
  const handlers = new Map<string, () => unknown>();
  const markers: unknown[] = [];
  registerHarnessBridge({
    registerCommand: (name: string, command: { handler: never }) => commands.set(name, command.handler),
    on: (event: string, handler: never) => handlers.set(event, handler),
    appendEntry: (_type: string, data: unknown) => markers.push(data),
  } as never);
  const idle = { isIdle: () => true };

  commands.get(TURN_MARKER_COMMAND)!("refused", idle);
  commands.get(TURN_REFUSED_COMMAND)!("", idle);
  handlers.get("agent_start")!();

  expect(markers).toEqual([{ turn: "refused" }, { turn: expect.any(String) }]);
});

function collectTurn(events: AsyncIterator<EngineEvent>): Promise<EngineEvent[]> {
  return eventsUntil(events, (event) => event.type === "turn.ended");
}
