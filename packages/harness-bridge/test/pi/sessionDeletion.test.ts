import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readdir, readFile, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import { EngineError, type AgentDefinition, type Engine, type HarnessId, type ModelId, type SessionId } from "harness-bridge";

import { stopService } from "../../src/pi/client";
import { busyUntilAborted, FAKE_PI_MODEL, fakePiPrompt, reply, writeFileToolCall } from "../support/fakePi";
import { connectQuietPi, whileTerminalPiHolds } from "../support/quietService";
import { createFakeSession, findSessionFile, waitFor } from "../support/piSessions";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TEST_TIMEOUT_MS = 30_000;
const WRITTEN_FILE = "kept.txt";
const WRITTEN_CONTENT = "kept\n";
// The logs keep events for replay, so they may still name a deleted session.
const STATE_FILES_KEEPING_IDS = [join("events", "all.jsonl"), "service.log"];

let root: string;
let agentDir: string;
let stateDir: string;
let engine: Engine;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-session-deletion-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  await mkdir(agentDir);
  engine = await connectQuietEngine();
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

function connectQuietEngine(): Promise<Engine> {
  return connectQuietPi({ agentDir, stateDir });
}

async function newWorkspace(): Promise<string> {
  const workspace = join(root, `workspace-${crypto.randomUUID().slice(0, 8)}`);
  await mkdir(workspace);
  return workspace;
}

async function newSession(workspace: string): Promise<SessionId> {
  return createFakeSession(engine, { agent: AGENT, workspace });
}

const sessionFileOf = (session: SessionId) => findSessionFile(agentDir, session);

async function exists(path: string): Promise<boolean> {
  return stat(path).then(
    () => true,
    () => false,
  );
}

async function processesNaming(file: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", file]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "");
}

async function stateEntriesNaming(session: SessionId): Promise<string[]> {
  const paths = await readdir(stateDir, { recursive: true });
  const naming: string[] = [];
  for (const path of paths) {
    if (path.includes(session)) naming.push(path);
    else if (await isFileNaming(join(stateDir, path), session)) naming.push(path);
  }
  return naming.filter((path) => !STATE_FILES_KEEPING_IDS.includes(path));
}

async function isFileNaming(path: string, session: SessionId): Promise<boolean> {
  const stats = await stat(path).catch(() => null);
  if (stats === null || !stats.isFile()) return false;
  return (await readFile(path, "utf8")).includes(session);
}

test(
  "deleting a session with a running turn leaves nothing of it but what the turn wrote to the workspace",
  async () => {
    const workspace = await newWorkspace();
    const session = await newSession(workspace);
    await engine.archive(session, true);
    const file = await sessionFileOf(session);
    await engine.send(session, {
      message: [{ type: "text", text: fakePiPrompt(writeFileToolCall(WRITTEN_FILE, WRITTEN_CONTENT), busyUntilAborted()) }],
    });
    await waitFor(async () => await exists(join(workspace, WRITTEN_FILE)));
    expect(await processesNaming(file)).not.toEqual([]);
    expect(await stateEntriesNaming(session)).not.toEqual([]);

    await engine.deleteSession(session);

    expect(await processesNaming(file)).toEqual([]);
    expect(await exists(file)).toBe(false);
    expect(await stateEntriesNaming(session)).toEqual([]);
    expect(await readFile(join(workspace, WRITTEN_FILE), "utf8")).toBe(WRITTEN_CONTENT);

    const later = await newSession(workspace);
    const laterTurn = await engine.send(later, { message: [{ type: "text", text: reply("still here") }] });
    expect(await engine.awaitTurn(laterTurn)).toMatchObject({ status: "completed" });

    await engine.close();
    await stopService(stateDir);
    engine = await connectQuietEngine();
    const listedIds = (await engine.list({ workspace })).items.map((summary) => summary.id);
    expect(listedIds).toEqual([later]);
  },
  TEST_TIMEOUT_MS,
);

test(
  "deleting a session a terminal Pi holds rejects open_elsewhere and keeps its file",
  async () => {
    const workspace = await newWorkspace();
    const session = await newSession(workspace);
    const file = await sessionFileOf(session);
    const bytesBefore = await readFile(file);

    await whileTerminalPiHolds({ file, workspace, stateDir }, async () => {
      const refusal = await engine.deleteSession(session).catch((error: unknown) => error);
      expect(refusal).toBeInstanceOf(EngineError);
      expect(refusal).toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
    });

    expect(await readFile(file)).toEqual(bytesBefore);
    expect((await engine.getSession(session)).id).toBe(session);
  },
  TEST_TIMEOUT_MS,
);

test(
  "deleting a gated session removes its tool gate",
  async () => {
    const workspace = await newWorkspace();
    const gated = await engine.createSession({
      agent: AGENT,
      harness: PI_BARE,
      model: MODEL,
      workspace,
      hooks: { beforeTool: { decide: () => ({ allow: true }) } },
    });
    expect(await stateEntriesNaming(gated.id)).not.toEqual([]);

    await engine.deleteSession(gated.id);

    expect(await stateEntriesNaming(gated.id)).toEqual([]);
  },
  TEST_TIMEOUT_MS,
);
