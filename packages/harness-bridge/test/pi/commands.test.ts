// Harness commands of the Pi engine end to end, on the fake Pi's native mode with throwaway agent and state dirs:
// the listing (prompt template and extension commands, never the engine's own turn marker and inject commands), an
// extension command run at once without a turn (also inside a running turn), a prompt template run as a turn of its
// own, a refused engine command or unknown name, an extension command refused open_elsewhere while an orphaned
// stand-in for a terminal Pi holds the session, the native item of a displayed custom message a command sends.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readdir, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import {
  EngineError,
  type AgentDefinition,
  type Engine,
  type EngineEvent,
  type HarnessId,
  type ModelId,
  type SessionId,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import registerHarnessBridge, { INJECT_COMMAND, TURN_MARKER_COMMAND, TURN_REFUSED_COMMAND } from "../../src/pi/piExtension";
import { busyUntilAborted, FAKE_PI_COMMANDS, FAKE_PI_MODEL, fakePiNativeCommand, fakePiPrompt, reply, streamedText } from "../support/fakePi";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const TURN_TIMEOUT_MS = 30_000;
const PROCESS_POLL_INTERVAL_MS = 50;
/** What the stand-in for a terminal Pi runs: nothing, until it is killed. */
const STAND_IN_CODE = "setInterval(() => {}, 1000)";
/** The test extension's command: it records its arguments as a `custom` entry of `RECORD_TYPE`. */
const RECORD_COMMAND = "record-args";
const RECORD_TYPE = "commands-test.ran";
/** The test extension's command that starts a run with its arguments as a message of the extension. */
const SELF_START_COMMAND = "self-start";
/** The test extension's command that answers only once the running turn settled, as one calling `waitForIdle` does. */
const UNTIL_SETTLED_COMMAND = "until-settled";
/** The test extension's command that sends a hidden and a displayed message, the displayed one with its arguments. */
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

let root: string;
let agentDir: string;
let stateDir: string;
let workspace: string;
let agent: AgentDefinition;
let engine: Engine;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-commands-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  workspace = join(root, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  const extension = join(root, "recordArgs.ts");
  await writeFile(extension, TEST_EXTENSION);
  agent = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [], extras: { extensions: [extension] } };
  engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

async function newSession(): Promise<SessionId> {
  return (await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace })).id;
}

async function sessionFileOf(session: SessionId): Promise<string> {
  const sessionsDirectory = join(agentDir, "sessions");
  const files = await readdir(sessionsDirectory, { recursive: true });
  const file = files.find((name) => name.endsWith(`_${session}.jsonl`));
  if (file === undefined) throw new Error(`No session file of ${session} below ${sessionsDirectory}`);
  return join(sessionsDirectory, file);
}

/** The session file's entries of `customType`. */
async function customEntries(session: SessionId, customType: string): Promise<{ data?: unknown }[]> {
  const lines = (await readFile(await sessionFileOf(session), "utf8")).split("\n").filter((line) => line !== "");
  const entries = lines.map((line) => JSON.parse(line) as { type: string; customType?: string; data?: unknown });
  return entries.filter((entry) => entry.type === "custom" && entry.customType === customType);
}

async function rejectionOf(operation: Promise<unknown>): Promise<EngineError> {
  try {
    await operation;
  } catch (error) {
    if (error instanceof EngineError) return error;
    throw error;
  }
  throw new Error("Expected the operation to reject, it resolved");
}

test(
  "commands lists the prompt template and extension commands of a session without a Pi process",
  async () => {
    const listed = await engine.commands(await newSession());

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

    expect(await engine.runCommand(session, { name: RECORD_COMMAND, args: "first second" })).toBeNull();
    expect((await customEntries(session, RECORD_TYPE)).map((entry) => entry.data)).toEqual([{ args: "first second" }]);
    expect((await engine.getSession(session)).status).toBe("idle");
  },
  TURN_TIMEOUT_MS,
);

test(
  "an extension command runs inside a running turn without waiting for its end",
  async () => {
    const session = await newSession();
    const busyTurn = await engine.send(session, { message: [{ type: "text", text: busyUntilAborted() }] });
    try {
      expect(await engine.runCommand(session, { name: RECORD_COMMAND, args: "while busy" })).toBeNull();
      expect((await engine.getSession(session)).status).toBe("running");
    } finally {
      await engine.interrupt(session);
    }
    expect(await engine.awaitTurn(busyTurn)).toEqual({ status: "interrupted" });
    expect((await customEntries(session, RECORD_TYPE)).map((entry) => entry.data)).toEqual([{ args: "while busy" }]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a prompt template command runs as a turn of its own whose user item is the command",
  async () => {
    const session = await newSession();
    const turn = await engine.runCommand(session, { name: FAKE_PI_COMMANDS.turnStarting, args: "src" });
    if (turn === null) throw new Error("The prompt template command answered no turn");

    expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
    const turnItems = (await engine.transcript(session)).items.filter((item) => item.turn === turn);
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
    const listedNames = (await engine.commands(session)).map((listed) => listed.name);

    const refusal = await rejectionOf(engine.runCommand(session, command));

    expect(listedNames).toEqual(expect.arrayContaining([FAKE_PI_COMMANDS.turnStarting, FAKE_PI_COMMANDS.turnless]));
    expect(listedNames).not.toContain(command.name);
    expect(refusal.code).toBe("not_found");
    expect(await customEntries(session, "harness-bridge.turn")).toEqual([]);
    expect((await engine.transcript(session)).items.filter((item) => item.type === "context_injected")).toEqual([]);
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
  "an extension command on a session a terminal Pi holds rejects open_elsewhere and leaves its file",
  async () => {
    const session = await newSession();
    const file = await sessionFileOf(session);
    const bytesBefore = await readFile(file);

    await whileTerminalPiHolds(file, async () => {
      const refusal = await rejectionOf(engine.runCommand(session, { name: RECORD_COMMAND, args: "while held" }));
      expect(refusal).toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
    });

    expect(await readFile(file)).toEqual(bytesBefore);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a run an extension starts on an idle session is a turn: it shows running, ends once and leaves the session free",
  async () => {
    const session = await newSession();
    const events = engine.events({ session })[Symbol.asyncIterator]();
    try {
      await engine.runCommand(session, { name: SELF_START_COMMAND, args: reply("started by the extension") });
      const streamed = await collectTurn(events);

      const started = streamed.find((event) => event.type === "turn.started")!;
      const ended = streamed.at(-1)!;
      expect(ended).toMatchObject({ type: "turn.ended", turn: started.turn, result: { status: "completed" } });
      const { items } = await engine.transcript(session);
      expect(items.find((item) => item.type === "assistant")).toMatchObject({ text: "started by the extension", turn: started.turn });

      const next = await engine.send(session, { message: [{ type: "text", text: reply("the user's turn") }] });
      expect(next).not.toBe(started.turn);
      expect((await engine.awaitTurn(next)).status).toBe("completed");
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
    const turn = await engine.send(session, { message: [{ type: "text", text: reply("before") }] });
    await engine.awaitTurn(turn);
    const events = engine.events({ session })[Symbol.asyncIterator]();
    try {
      await engine.runCommand(session, { name: NOTIFY_COMMAND, args: "/work/a.txt" });
      await engine.send(session, { message: [{ type: "text", text: reply("after") }] });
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
      const { items } = await engine.transcript(session);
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
    const events = engine.events({ session })[Symbol.asyncIterator]();
    try {
      await engine.runCommand(session, { name: SELF_START_COMMAND, args: busyUntilAborted() });
      await collectUntil(events, (event) => event.type === "turn.started");
      expect((await engine.getSession(session)).status).toBe("running");

      await engine.interrupt(session);

      expect((await collectTurn(events)).at(-1)).toMatchObject({ type: "turn.ended", result: { status: "interrupted" } });
      expect((await engine.getSession(session)).status).toBe("idle");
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
    const turn = await engine.send(session, { message: [{ type: "text", text: slowText }] });
    await engine.send(session, { message: [{ type: "text", text: `/${UNTIL_SETTLED_COMMAND} waited` }], delivery: "steer" });
    expect((await engine.awaitTurn(turn)).status).toBe("completed");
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
  return collectUntil(events, (event) => event.type === "turn.ended");
}

/** Reads `events` until `isLast` holds for one, which is included. */
async function collectUntil(events: AsyncIterator<EngineEvent>, isLast: (event: EngineEvent) => boolean): Promise<EngineEvent[]> {
  const collected: EngineEvent[] = [];
  while (true) {
    const { done, value } = await events.next();
    if (done) throw new Error(`The events ended before the last one expected: ${JSON.stringify(collected)}`);
    collected.push(value);
    if (isLast(value)) return collected;
  }
}
