// The Pi engine's `setModel` end to end, on the fake Pi's native mode with throwaway agent and state dirs: a change on
// an idle session with and without a running Pi process shows in `getSession` and in the session file as Pi records
// it, and the next turn runs on the new model; with a running Pi whose settings give a model switch another level, the
// reported level is the one Pi runs with and a level passed along holds; a thinking level alone changes only the
// level; `rename`, which is recorded the same way; both while a turn's Pi process starts or is replaced; an unknown
// model rejects `invalid_input` and leaves the session and its file as they were. Turns another writer added before a model change or a rename stay in the conversation, and a
// terminal Pi in the same folder blocks no later message (that test runs its own service, since the quiet one sees no
// other process).
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { appendFile, mkdir, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import {
  EngineError,
  type AgentDefinition,
  type Engine,
  type HarnessId,
  type ModelId,
  type SessionId,
  type ThinkingLevel,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import { parseSessionFile, type PiEntry } from "../../src/pi/sessionFile";
import {
  busyUntilAborted,
  FAKE_PI_MESSAGE_USAGE,
  FAKE_PI_MODEL,
  FAKE_PI_SECOND_MODEL,
  fakePiNativeCommand,
  fakePiPrompt,
  revealConversation,
} from "../support/fakePi";
import { startQuietService } from "../support/quietService";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const SECOND_MODEL = `${FAKE_PI_SECOND_MODEL.provider}/${FAKE_PI_SECOND_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TURN_TIMEOUT_MS = 30_000;
const STAND_IN_CODE = "setInterval(() => {}, 1000)";
const SLOW_START_SECONDS = 1;

let root: string;
let agentDir: string;
let stateDir: string;
let workspace: string;
let engine: Engine;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-model-switch-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  workspace = join(root, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  await startQuietService({ agentDir, stateDir });
  engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

async function newSession(thinking: ThinkingLevel = "off", agent: AgentDefinition = AGENT): Promise<SessionId> {
  return (await engine.createSession({ agent, harness: PI_BARE, model: MODEL, thinking, workspace })).id;
}

/** The session file's last `thinking_level_change`: the level Pi runs with. */
async function lastThinkingLevelChange(session: SessionId): Promise<PiEntry | undefined> {
  return (await entriesOf(session)).findLast((entry) => entry.type === "thinking_level_change");
}

async function runTurn(session: SessionId, text: string, through: Engine = engine): Promise<void> {
  const turn = await through.send(session, { message: [{ type: "text", text }] });
  expect((await through.awaitTurn(turn)).status).toBe("completed");
}

/** Appends a user message and its answer as a terminal Pi would, chained to the file's last entry. */
async function appendTerminalExchange(session: SessionId, userText: string, answerText: string): Promise<void> {
  const parentId = (await entriesOf(session)).at(-1)!.id;
  const userId = crypto.randomUUID().slice(0, 8);
  const answerId = crypto.randomUUID().slice(0, 8);
  const now = Date.now();
  const timestamp = new Date(now).toISOString();
  const user = { role: "user", content: [{ type: "text", text: userText }], timestamp: now };
  const answer = {
    role: "assistant",
    content: [{ type: "text", text: answerText }],
    usage: { ...FAKE_PI_MESSAGE_USAGE, cost: { total: 0 } },
    stopReason: "stop",
    provider: FAKE_PI_MODEL.provider,
    model: FAKE_PI_MODEL.id,
    timestamp: now,
  };
  const lines = [
    { type: "message", id: userId, parentId, timestamp, message: user },
    { type: "message", id: answerId, parentId: userId, timestamp, message: answer },
  ];
  await appendFile(await sessionFileOf(session), lines.map((line) => `${JSON.stringify(line)}\n`).join(""));
}

/** The user and assistant texts of the session's transcript, in order. */
async function transcriptTexts(session: SessionId): Promise<string[]> {
  const { items } = await engine.transcript(session);
  return items.flatMap((item) => {
    if (item.type === "assistant") return [item.text];
    if (item.type === "user") return item.content.flatMap((part) => (part.type === "text" ? [part.text] : []));
    return [];
  });
}

/** Starts a stand-in for a terminal Pi in `workspace` that names no session; answers its pid. */
async function startTerminalPi(): Promise<number> {
  const piProgram = join(await mkdtemp(join(root, "stand-in-")), "pi");
  await symlink(process.execPath, piProgram);
  // Started through a shell that exits at once: the stand-in is an orphan, no descendant of this test or the service.
  const { stdout } = await execFileAsync(
    "sh",
    ["-c", '"$@" </dev/null >/dev/null 2>&1 & echo $!', "sh", piProgram, "-e", STAND_IN_CODE],
    { cwd: workspace },
  );
  return Number(stdout.trim());
}

/** The session's file below the agent dir, found by Pi's file name `<timestamp>_<id>.jsonl`. */
async function sessionFileOf(session: SessionId): Promise<string> {
  const matches = await Array.fromAsync(new Bun.Glob(`sessions/*/*_${session}.jsonl`).scan({ cwd: agentDir }));
  expect(matches).toHaveLength(1);
  return join(agentDir, matches[0]!);
}

async function entriesOf(session: SessionId): Promise<PiEntry[]> {
  return parseSessionFile(await readFile(await sessionFileOf(session))).entries;
}

/** The model of the session's last assistant message, as `<provider>/<id>`. */
async function lastAssistantModel(session: SessionId): Promise<string> {
  const assistantMessages = (await entriesOf(session)).flatMap((entry) =>
    entry.type === "message" && entry.message.role === "assistant" ? [entry.message] : [],
  );
  const last = assistantMessages.at(-1)!;
  return `${last.provider}/${last.model}`;
}

function countOf(entries: readonly PiEntry[], type: PiEntry["type"]): number {
  return entries.filter((entry) => entry.type === type).length;
}

/** The ids of the processes whose command line names `pattern`. */
async function processesNaming(pattern: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", pattern]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "");
}

test(
  "setModel on a session without a Pi process records the change without starting one; the next turn runs with it",
  async () => {
    const session = await newSession();
    const file = await sessionFileOf(session);

    const changed = await engine.setModel(session, { model: SECOND_MODEL, thinking: "high" });
    expect(changed).toMatchObject({ model: SECOND_MODEL, thinking: "high", status: "idle" });
    expect(await engine.getSession(session)).toMatchObject({ model: SECOND_MODEL, thinking: "high" });
    expect(await processesNaming(file)).toEqual([]);
    const entries = await entriesOf(session);
    expect(entries.slice(-2)).toMatchObject([
      { type: "model_change", provider: FAKE_PI_SECOND_MODEL.provider, modelId: FAKE_PI_SECOND_MODEL.id },
      { type: "thinking_level_change", thinkingLevel: "high" },
    ]);
    expect(entries.at(-1)!.parentId).toBe(entries.at(-2)!.id);

    await runTurn(session, "hello on the second model");
    expect(await lastAssistantModel(session)).toBe(SECOND_MODEL);
    expect(await engine.getSession(session)).toMatchObject({ model: SECOND_MODEL, thinking: "high" });
  },
  TURN_TIMEOUT_MS,
);

test(
  "setModel on an idle session with a running Pi process goes through it; the next turn runs with it",
  async () => {
    const session = await newSession();
    await runTurn(session, "hello on the first model");
    expect(await processesNaming(await sessionFileOf(session))).not.toEqual([]);

    const changed = await engine.setModel(session, { model: SECOND_MODEL, thinking: "medium" });
    expect(changed).toMatchObject({ model: SECOND_MODEL, thinking: "medium" });
    expect(await engine.getSession(session)).toMatchObject({ model: SECOND_MODEL, thinking: "medium" });
    expect((await entriesOf(session)).slice(-2)).toMatchObject([
      { type: "model_change", modelId: FAKE_PI_SECOND_MODEL.id },
      { type: "thinking_level_change", thinkingLevel: "medium" },
    ]);

    await runTurn(session, "hello on the second model");
    expect(await lastAssistantModel(session)).toBe(SECOND_MODEL);
  },
  TURN_TIMEOUT_MS,
);

test(
  "rename is recorded as Pi's own session name, with and without a running Pi process",
  async () => {
    const session = await newSession();
    await engine.rename(session, "Named before a run");
    expect((await entriesOf(session)).at(-1)).toMatchObject({ type: "session_info", name: "Named before a run" });

    await runTurn(session, "hello");
    expect(await processesNaming(await sessionFileOf(session))).not.toEqual([]);
    const { updatedAt } = await engine.getSession(session);
    await engine.rename(session, "Named while Pi runs");
    expect((await entriesOf(session)).at(-1)).toMatchObject({ type: "session_info", name: "Named while Pi runs" });
    expect(await engine.getSession(session)).toMatchObject({ title: "Named while Pi runs", updatedAt });
  },
  TURN_TIMEOUT_MS,
);

test(
  "rename after another writer added turns to an idle session with a running Pi keeps them in the conversation",
  async () => {
    const session = await newSession();
    await runTurn(session, "before the terminal");
    await appendTerminalExchange(session, "asked in the terminal", "answered in the terminal");
    const textsBefore = await transcriptTexts(session);

    await engine.rename(session, "Named after the terminal");

    expect(await engine.getSession(session)).toMatchObject({ title: "Named after the terminal" });
    expect(await transcriptTexts(session)).toEqual(textsBefore);
  },
  TURN_TIMEOUT_MS,
);

test(
  "setModel after another writer added turns to an idle session with a running Pi keeps them in the conversation",
  async () => {
    const session = await newSession();
    await runTurn(session, "before the terminal");
    await appendTerminalExchange(session, "asked in the terminal", "answered in the terminal");
    const textsBefore = await transcriptTexts(session);
    expect(textsBefore).toContain("asked in the terminal");

    const changed = await engine.setModel(session, { model: SECOND_MODEL, thinking: "high" });
    expect(changed).toMatchObject({ model: SECOND_MODEL, thinking: "high" });
    expect(await transcriptTexts(session)).toEqual(textsBefore);

    await runTurn(session, revealConversation());
    const knownToAgent = (await transcriptTexts(session)).at(-1)!;
    expect(knownToAgent).toContain("before the terminal");
    expect(knownToAgent).toContain("asked in the terminal");
    expect(knownToAgent).toContain("answered in the terminal");
    expect(await lastAssistantModel(session)).toBe(SECOND_MODEL);
  },
  TURN_TIMEOUT_MS,
);

test(
  "with a terminal Pi in the same folder, a message after setModel on an idle session with a running Pi is accepted",
  async () => {
    const watchingStateDir = join(root, "watching-state");
    const watchingEngine = await connectPi({ agentDir, stateDir: watchingStateDir, piCommand: fakePiNativeCommand() });
    let terminalPid: number | undefined;
    try {
      const { id } = await watchingEngine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace });
      await runTurn(id, "before the model change", watchingEngine);
      terminalPid = await startTerminalPi();

      await watchingEngine.setModel(id, { model: SECOND_MODEL });
      await runTurn(id, "after the model change", watchingEngine);
      expect(await lastAssistantModel(id)).toBe(SECOND_MODEL);
    } finally {
      if (terminalPid !== undefined) process.kill(terminalPid, "SIGKILL");
      await watchingEngine.close();
      await stopService(watchingStateDir);
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "a rename while a turn replaces a Pi process that is behind the file is made without waiting for the turn's end",
  async () => {
    const session = await newSession();
    await runTurn(session, "before the terminal");
    await appendTerminalExchange(session, "asked in the terminal", "answered in the terminal");

    const sent = engine.send(session, { message: [{ type: "text", text: fakePiPrompt(busyUntilAborted()) }] });
    await engine.rename(session, "Named while Pi is replaced");
    expect(await engine.getSession(session)).toMatchObject({ title: "Named while Pi is replaced", status: "running" });

    const turn = await sent;
    await engine.interrupt(session);
    expect((await engine.awaitTurn(turn)).status).toBe("interrupted");
    expect(await transcriptTexts(session)).toContain("asked in the terminal");
    expect(countOf(await entriesOf(session), "session_info")).toBe(1);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a rename and a model switch while the turn's Pi process starts are made once, without waiting for the turn's end",
  async () => {
    const slowRoot = await mkdtemp(join(root, "slow-"));
    const piCommand = ["sh", "-c", `sleep ${SLOW_START_SECONDS}; exec "$@"`, "sh", ...fakePiNativeCommand()];
    const slow = { agentDir: join(slowRoot, "agent"), stateDir: join(slowRoot, "state"), piCommand };
    await mkdir(slow.agentDir);
    await startQuietService(slow);
    const slowEngine = await connectPi(slow);
    try {
      const { id } = await slowEngine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, thinking: "off", workspace });
      const sent = slowEngine.send(id, { message: [{ type: "text", text: fakePiPrompt(busyUntilAborted()) }] });
      while ((await slowEngine.getSession(id)).status !== "running") await Bun.sleep(5);

      await Promise.all([slowEngine.rename(id, "Named while Pi starts"), slowEngine.setModel(id, { model: SECOND_MODEL })]);
      expect(await slowEngine.getSession(id)).toMatchObject({ title: "Named while Pi starts", model: SECOND_MODEL, status: "running" });

      const turn = await sent;
      await slowEngine.interrupt(id);
      expect((await slowEngine.awaitTurn(turn)).status).toBe("interrupted");
      const [file] = await Array.fromAsync(new Bun.Glob(`sessions/*/*_${id}.jsonl`).scan({ cwd: slow.agentDir }));
      const { entries } = parseSessionFile(await readFile(join(slow.agentDir, file!)));
      expect(countOf(entries, "session_info")).toBe(1);
      expect(entries.filter((entry) => entry.type === "model_change" && "modelId" in entry && entry.modelId === FAKE_PI_SECOND_MODEL.id)).toHaveLength(1);
    } finally {
      await slowEngine.close();
      await stopService(slow.stateDir);
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "setModel on a running Pi whose settings set the level on a model switch reports Pi's level; a passed level holds",
  async () => {
    await writeFile(join(agentDir, "settings.json"), JSON.stringify({ defaultThinkingLevel: "high" }));
    const agentWithSettings: AgentDefinition = {
      ...AGENT,
      extras: { extensions: [], settingsKeys: ["defaultThinkingLevel"] },
    };
    try {
      const session = await newSession("low", agentWithSettings);
      await runTurn(session, "hello on the first model");

      const keptLevel = await engine.setModel(session, { model: SECOND_MODEL, thinking: "low" });
      expect(keptLevel).toMatchObject({ model: SECOND_MODEL, thinking: "low" });
      expect(await lastThinkingLevelChange(session)).toMatchObject({ thinkingLevel: "low" });

      const settingsLevel = await engine.setModel(session, { model: MODEL });
      expect(settingsLevel).toMatchObject({ model: MODEL, thinking: "high" });
      expect(await lastThinkingLevelChange(session)).toMatchObject({ thinkingLevel: "high" });
    } finally {
      await rm(join(agentDir, "settings.json"));
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "setModel with a thinking level alone changes only the level",
  async () => {
    const session = await newSession("low");
    const before = await entriesOf(session);

    const changed = await engine.setModel(session, { thinking: "minimal" });
    expect(changed).toMatchObject({ model: MODEL, thinking: "minimal" });
    const after = await entriesOf(session);
    expect(countOf(after, "model_change")).toBe(countOf(before, "model_change"));
    expect(after.slice(before.length)).toMatchObject([{ type: "thinking_level_change", thinkingLevel: "minimal" }]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "setModel with an unknown model rejects invalid_input and leaves the session as it was",
  async () => {
    const session = await newSession();
    const summaryBefore = await engine.getSession(session);
    const fileBefore = await readFile(await sessionFileOf(session), "utf8");

    const error = await engine.setModel(session, { model: "fake/not-offered" as ModelId, thinking: "high" }).then(
      () => undefined,
      (rejection: unknown) => rejection,
    );
    expect(error).toBeInstanceOf(EngineError);
    expect(error).toMatchObject({ code: "invalid_input" });
    expect(await engine.getSession(session)).toEqual(summaryBefore);
    expect(await readFile(await sessionFileOf(session), "utf8")).toBe(fileBefore);
  },
  TURN_TIMEOUT_MS,
);
