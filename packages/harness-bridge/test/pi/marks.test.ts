// `archive` and `pin` on the Pi engine, on the fake Pi's native mode with throwaway agent and state dirs: the marks
// show in `getSession` and `list` with its filters, hold across a service restart, leave the session file's bytes as
// they were, are gone once forgotten, and an unknown session rejects `not_found`.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdir, mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { EngineError, type AgentDefinition, type Engine, type HarnessId, type ModelId, type SessionId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import { forgetMarks } from "../../src/pi/marks";
import { FAKE_PI_MODEL, fakePiNativeCommand } from "../support/fakePi";

const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TEST_TIMEOUT_MS = 30_000;

let root: string;
let agentDir: string;
let stateDir: string;
let engine: Engine;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-marks-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  await mkdir(agentDir);
  engine = await connectEngine();
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

function connectEngine(): Promise<Engine> {
  return connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
}

async function newWorkspace(): Promise<string> {
  const workspace = join(root, `workspace-${crypto.randomUUID().slice(0, 8)}`);
  await mkdir(workspace);
  return workspace;
}

async function createSession(workspace: string): Promise<SessionId> {
  return (await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace })).id;
}

/** The bytes of the session's file below `<agentDir>/sessions`. */
async function sessionFileBytes(session: SessionId): Promise<Buffer> {
  const sessionsDir = join(agentDir, "sessions");
  const files = (await readdir(sessionsDir, { recursive: true })).filter((path) => path.endsWith(".jsonl"));
  for (const file of files) {
    const bytes = await readFile(join(sessionsDir, file));
    if (bytes.toString("utf8").split("\n", 1)[0]!.includes(session)) return bytes;
  }
  throw new Error(`No session file holds ${session}`);
}

async function listedIds(workspace: string, filter: { archived?: boolean; pinned?: boolean }): Promise<SessionId[]> {
  return (await engine.list({ workspace, ...filter })).items.map((session) => session.id);
}

async function marksOf(session: SessionId): Promise<{ archived: boolean; pinned: boolean }> {
  const { archived, pinned } = await engine.getSession(session);
  return { archived, pinned };
}

test("archive and pin show in getSession and list with its filters, without touching the session file", async () => {
  const workspace = await newWorkspace();
  const [archived, pinned, unmarked] = [await createSession(workspace), await createSession(workspace), await createSession(workspace)];
  const bytesBefore = await sessionFileBytes(archived);

  await engine.archive(archived, true);
  await engine.pin(pinned, true);

  expect(await marksOf(archived)).toEqual({ archived: true, pinned: false });
  expect(await marksOf(pinned)).toEqual({ archived: false, pinned: true });
  expect(await listedIds(workspace, { archived: true })).toEqual([archived]);
  expect((await listedIds(workspace, { archived: false })).sort()).toEqual([pinned, unmarked].sort());
  expect(await listedIds(workspace, { pinned: true })).toEqual([pinned]);
  expect(await listedIds(workspace, { archived: false, pinned: false })).toEqual([unmarked]);
  expect(await sessionFileBytes(archived)).toEqual(bytesBefore);

  await engine.archive(archived, false);
  expect(await marksOf(archived)).toEqual({ archived: false, pinned: false });
}, TEST_TIMEOUT_MS);

test("marks hold after the service was stopped and started again", async () => {
  const workspace = await newWorkspace();
  const session = await createSession(workspace);
  await engine.archive(session, true);
  await engine.pin(session, true);

  await engine.close();
  await stopService(stateDir);
  engine = await connectEngine();

  expect(await marksOf(session)).toEqual({ archived: true, pinned: true });
  expect(await listedIds(workspace, { archived: true, pinned: true })).toEqual([session]);
}, TEST_TIMEOUT_MS);

test("a session's marks are gone once forgotten, other sessions' marks stay", async () => {
  const workspace = await newWorkspace();
  const [forgotten, kept] = [await createSession(workspace), await createSession(workspace)];
  for (const session of [forgotten, kept]) {
    await engine.archive(session, true);
    await engine.pin(session, true);
  }

  await forgetMarks(stateDir, forgotten);

  expect(await marksOf(forgotten)).toEqual({ archived: false, pinned: false });
  expect(await marksOf(kept)).toEqual({ archived: true, pinned: true });
}, TEST_TIMEOUT_MS);

test("archive and pin of an unknown session reject not_found", async () => {
  const unknown = "unknown-session" as SessionId;
  for (const operation of [() => engine.archive(unknown, true), () => engine.pin(unknown, true)]) {
    const rejection = await operation().then(
      () => undefined,
      (error: unknown) => error,
    );
    expect(rejection).toBeInstanceOf(EngineError);
    expect(rejection).toMatchObject({ code: "not_found" });
  }
});
