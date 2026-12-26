// `setAgent` against a session's resting Pi process, on the fake Pi's native mode with throwaway agent and state dirs:
// an idle process is closed so the next turn starts from the new setup, unless only copied agent dir files changed;
// an equal definition closes it only when a context file's text changed;
// a process running a turn is left alive.
// `moveSession` likewise: the next turn's process runs in the new workspace, with setup and conversation kept.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readFile, readlink, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type { AgentDefinition, Engine, EngineEvent, HarnessId, ModelId, SessionId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import { sessionLaunchPaths } from "../../src/pi/launch";
import {
  FAKE_PI_MODEL,
  fakePiNativeCommand,
  fakePiPrompt,
  loadedDefinition,
  streamedText,
} from "../support/fakePi";
import { startQuietService } from "../support/quietService";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const TURN_TIMEOUT_MS = 30_000;

let root: string;
let agentDir: string;
let stateDir: string;
let workspace: string;
let engine: Engine;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-idle-close-"));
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

/** A definition whose system prompt is a marker of its own. */
function markedDefinition(): AgentDefinition {
  const systemPrompt = `marker-${crypto.randomUUID().slice(0, 8)}`;
  return { systemPrompt, tools: [], mcpServers: [], skills: [], contextFiles: [] };
}

async function newSession(agent = markedDefinition()): Promise<SessionId> {
  return (await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace })).id;
}

/** The system prompt the session's Pi process was started with, as the fake's `loadedDefinition` reports it. */
async function loadedInstructionsOf(session: SessionId): Promise<string> {
  const turn = await engine.send(session, { message: [{ type: "text", text: loadedDefinition() }] });
  expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
  const { items } = await engine.transcript(session);
  const [reply] = items.flatMap((item) => (item.turn === turn && item.type === "assistant" ? [item.text] : []));
  return (JSON.parse(reply!) as { instructions: string }).instructions;
}

async function pidsMatching(pattern: string): Promise<number[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", pattern]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "").map(Number);
}

async function isAlive(pid: number): Promise<boolean> {
  const commandLine = await readFile(`/proc/${pid}/cmdline`, "utf8").catch(() => "");
  return commandLine !== "";
}

/** Resolves once the session's events show a turn started. */
async function turnStarted(session: SessionId): Promise<void> {
  const isTurnStarted = (event: EngineEvent) => event.type === "turn.started";
  for await (const event of engine.events({ session })) if (isTurnStarted(event)) return;
}

test(
  "setAgent closes an idle session's Pi process, and the next turn runs on a process of the new setup",
  async () => {
    const session = await newSession();
    await loadedInstructionsOf(session);
    const [idlePid] = await pidsMatching(session);
    expect(idlePid).toBeDefined();

    const agent = markedDefinition();
    await engine.setAgent(session, agent);
    expect(await isAlive(idlePid!)).toBe(false);

    expect(await loadedInstructionsOf(session)).toContain(agent.systemPrompt);
    const [nextPid] = await pidsMatching(session);
    expect(nextPid).not.toBe(idlePid!);
  },
  TURN_TIMEOUT_MS,
);

test(
  "setAgent keeps the idle process when only copied files changed, which the next process start loads",
  async () => {
    const agent = markedDefinition();
    const withCopy = (content: string, isCodemodeEnabled = false) => {
      const extras = { extensions: [], agentDirFiles: { "copied.json": content }, codemode: isCodemodeEnabled };
      return { ...agent, extras };
    };
    const session = await newSession(withCopy("old"));
    const copiedFile = join(sessionLaunchPaths(stateDir, session).agentDir, "copied.json");
    await loadedInstructionsOf(session);
    const [idlePid] = await pidsMatching(session);

    await engine.setAgent(session, withCopy("new"));
    expect(await isAlive(idlePid!)).toBe(true);
    expect(await readFile(copiedFile, "utf8")).toBe("old");

    // Ends the idle process without a new setup
    await engine.moveSession(session, root);
    await loadedInstructionsOf(session);
    expect(await readFile(copiedFile, "utf8")).toBe("new");

    const [nextPid] = await pidsMatching(session);
    await engine.setAgent(session, withCopy("newer", true));
    expect(await isAlive(nextPid!)).toBe(false);
  },
  TURN_TIMEOUT_MS,
);

test(
  "setAgent with an equal definition closes the idle process only when a context file's text changed",
  async () => {
    const contextFile = join(root, "context.md");
    await writeFile(contextFile, "context-v1");
    const agent = { ...markedDefinition(), contextFiles: [{ path: contextFile }] };
    const session = await newSession(agent);
    await loadedInstructionsOf(session);
    const [idlePid] = await pidsMatching(session);

    await engine.setAgent(session, agent);
    expect(await isAlive(idlePid!)).toBe(true);

    await writeFile(contextFile, "context-v2");
    await engine.setAgent(session, agent);
    expect(await loadedInstructionsOf(session)).toContain("context-v2");
  },
  TURN_TIMEOUT_MS,
);

test(
  "setAgent during a running turn leaves that turn's Pi process alive",
  async () => {
    const session = await newSession();
    const started = turnStarted(session);
    const slowReply = fakePiPrompt(streamedText(["a slow", " reply"], { pauseMs: 300 }));
    const turn = await engine.send(session, { message: [{ type: "text", text: slowReply }] });
    await started;
    const [runningPid] = await pidsMatching(session);
    expect(runningPid).toBeDefined();

    await engine.setAgent(session, markedDefinition());
    expect(await isAlive(runningPid!)).toBe(true);
    expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
    expect(await pidsMatching(session)).toEqual([runningPid!]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "moveSession continues the conversation in the new workspace, also once the old one is gone",
  async () => {
    const oldWorkspace = join(root, "landed");
    const newWorkspace = join(root, "fresh");
    await Promise.all([mkdir(oldWorkspace), mkdir(newWorkspace)]);
    const agent = markedDefinition();
    const { id } = await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace: oldWorkspace });
    await loadedInstructionsOf(id);
    const { items: itemsBefore } = await engine.transcript(id);
    await rm(oldWorkspace, { recursive: true });

    expect(await engine.moveSession(id, newWorkspace)).toMatchObject({ id, workspace: newWorkspace });

    expect((await engine.transcript(id)).items).toEqual(itemsBefore);
    expect(await loadedInstructionsOf(id)).toContain(agent.systemPrompt);
    const [pid] = await pidsMatching(id);
    expect(await readlink(`/proc/${pid}/cwd`)).toBe(await realpath(newWorkspace));
    const { items: itemsAfter } = await engine.transcript(id);
    expect(itemsAfter.slice(0, itemsBefore.length)).toEqual(itemsBefore);
    expect(itemsAfter).toHaveLength(2 * itemsBefore.length);
  },
  TURN_TIMEOUT_MS,
);

test(
  "moveSession is refused during a running turn and for a folder that does not exist",
  async () => {
    const session = await newSession();
    await expect(engine.moveSession(session, join(root, "absent"))).rejects.toMatchObject({ code: "invalid_input" });

    const started = turnStarted(session);
    const slowReply = fakePiPrompt(streamedText(["a slow", " reply"], { pauseMs: 300 }));
    const turn = await engine.send(session, { message: [{ type: "text", text: slowReply }] });
    await started;
    await expect(engine.moveSession(session, root)).rejects.toMatchObject({ code: "conflict" });
    expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
    expect(await engine.getSession(session)).toMatchObject({ workspace });
  },
  TURN_TIMEOUT_MS,
);
