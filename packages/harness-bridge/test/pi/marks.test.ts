// `archive`, `pin` and visibility on the Pi engine, on the fake Pi's native mode with throwaway agent and state dirs: the marks
// show in `getSession` and `list` with its filters, hold across a service restart, leave the session file's bytes as
// they were, and are gone once forgotten.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { AgentDefinition, Engine, HarnessId, ModelId, SessionId } from "harness-bridge";

import { stopService } from "../../src/pi/client";
import { forgetMarks, readMarks } from "../../src/pi/marks";
import { FAKE_PI_MODEL } from "../support/fakePi";
import { connectQuietPi } from "../support/quietService";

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
  return connectQuietPi({ agentDir, stateDir });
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

test(
  "a hidden session never shows as listed in the events, holds across a restart and is gone with its marks",
  async () => {
    const workspace = await newWorkspace();
    const events = engine.events({ all: true })[Symbol.asyncIterator]();
    const { id } = await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace, visibility: "hidden" });
    expect((await events.next()).value).toMatchObject({ type: "session.updated", session: id, summary: { visibility: "hidden" } });
    await events.return?.();

    await engine.archive(id, true);
    await engine.archive(id, false);
    await engine.close();
    await stopService(stateDir);
    engine = await connectEngine();
    expect(await engine.getSession(id)).toMatchObject({ visibility: "hidden", archived: false });

    await engine.setVisibility(id, "listed");
    expect(await readFile(join(stateDir, "marks.json"), "utf8")).not.toContain(id);
  },
  TEST_TIMEOUT_MS,
);

test("an entry written before visibility existed reads as listed", async () => {
  const oldStateDir = await mkdtemp(join(root, "old-state-"));
  const session = "old-session" as SessionId;
  await writeFile(join(oldStateDir, "marks.json"), JSON.stringify({ [session]: { archived: true, pinned: false } }));
  expect((await readMarks(oldStateDir))(session)).toEqual({ archived: true, pinned: false, visibility: "listed" });
});

test(
  "no list overlapping the creation of hidden sessions answers one as listed",
  async () => {
    const workspace = await newWorkspace();
    // Many sessions make each look at the catalogue slow enough for others to queue behind it.
    await Promise.all(Array.from({ length: 150 }, () => createSession(workspace)));
    let isCreating = true;
    const seenListed = new Set<SessionId>();
    const lister = async () => {
      while (isCreating) for (const { id } of (await engine.list({ workspace, visibility: "listed" })).items) seenListed.add(id);
    };
    const listers = Array.from({ length: 4 }, lister);
    const hidden: SessionId[] = [];
    for (let index = 0; index < 20; index++) {
      const session = await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace, visibility: "hidden" });
      hidden.push(session.id);
    }
    isCreating = false;
    await Promise.all(listers);
    expect(seenListed.size).toBe(150);
    expect(hidden.filter((id) => seenListed.has(id))).toEqual([]);
  },
  TEST_TIMEOUT_MS,
);
