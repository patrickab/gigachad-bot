// Tests the archive, pin and visibility marks of sessions.
import { expect, test } from "bun:test";
import { mkdir, mkdtemp, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

import type { HarnessId, ModelId, SessionId } from "harness-bridge";

import { EMPTY_AGENT } from "../../src/conformance/subject";
import { stopService } from "../../src/pi/client";
import { forgetMarks, readMarks } from "../../src/pi/marks";
import { FAKE_PI_MODEL } from "../support/fakePi";
import { connectQuietPi, usePi } from "../support/quietService";
import { createFakeSession, findSessionFile } from "../support/piSessions";

const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const TEST_TIMEOUT_MS = 30_000;

const home = usePi();

async function newWorkspace(): Promise<string> {
  const workspace = join(home.root, `workspace-${crypto.randomUUID().slice(0, 8)}`);
  await mkdir(workspace);
  return workspace;
}

async function createSession(workspace: string): Promise<SessionId> {
  return createFakeSession(home.engine, { agent: EMPTY_AGENT, workspace });
}

async function sessionFileBytes(session: SessionId): Promise<Buffer> {
  return readFile(await findSessionFile(home.agentDir, session));
}

async function listedIds(workspace: string, filter: { archived?: boolean; pinned?: boolean }): Promise<SessionId[]> {
  return (await home.engine.list({ workspace, ...filter })).items.map((session) => session.id);
}

async function marksOf(session: SessionId): Promise<{ archived: boolean; pinned: boolean }> {
  const { archived, pinned } = await home.engine.getSession(session);
  return { archived, pinned };
}

test("archive and pin show in getSession and list with its filters, without touching the session file", async () => {
  const workspace = await newWorkspace();
  const [archived, pinned, unmarked] = [await createSession(workspace), await createSession(workspace), await createSession(workspace)];
  const bytesBefore = await sessionFileBytes(archived);

  await home.engine.archive(archived, true);
  await home.engine.pin(pinned, true);

  expect(await marksOf(archived)).toEqual({ archived: true, pinned: false });
  expect(await marksOf(pinned)).toEqual({ archived: false, pinned: true });
  expect(await listedIds(workspace, { archived: true })).toEqual([archived]);
  expect((await listedIds(workspace, { archived: false })).sort()).toEqual([pinned, unmarked].sort());
  expect(await listedIds(workspace, { pinned: true })).toEqual([pinned]);
  expect(await listedIds(workspace, { archived: false, pinned: false })).toEqual([unmarked]);
  expect(await sessionFileBytes(archived)).toEqual(bytesBefore);

  await home.engine.archive(archived, false);
  expect(await marksOf(archived)).toEqual({ archived: false, pinned: false });
}, TEST_TIMEOUT_MS);

test("marks hold after the service was stopped and started again", async () => {
  const workspace = await newWorkspace();
  const session = await createSession(workspace);
  await home.engine.archive(session, true);
  await home.engine.pin(session, true);

  await home.engine.close();
  await stopService(home.stateDir);
  home.engine = await connectQuietPi(home);

  expect(await marksOf(session)).toEqual({ archived: true, pinned: true });
  expect(await listedIds(workspace, { archived: true, pinned: true })).toEqual([session]);
}, TEST_TIMEOUT_MS);

test("a session's marks are gone once forgotten, other sessions' marks stay", async () => {
  const workspace = await newWorkspace();
  const [forgotten, kept] = [await createSession(workspace), await createSession(workspace)];
  for (const session of [forgotten, kept]) {
    await home.engine.archive(session, true);
    await home.engine.pin(session, true);
  }

  await forgetMarks(home.stateDir, forgotten);

  expect(await marksOf(forgotten)).toEqual({ archived: false, pinned: false });
  expect(await marksOf(kept)).toEqual({ archived: true, pinned: true });
}, TEST_TIMEOUT_MS);

test(
  "a hidden session never shows as listed in the events, holds across a restart and is gone with its marks",
  async () => {
    const workspace = await newWorkspace();
    const events = home.engine.events({ all: true })[Symbol.asyncIterator]();
    const { id } = await home.engine.createSession({ agent: EMPTY_AGENT, harness: PI_BARE, model: MODEL, workspace, visibility: "hidden" });
    expect((await events.next()).value).toMatchObject({ type: "session.updated", session: id, summary: { visibility: "hidden" } });
    await events.return?.();

    await home.engine.archive(id, true);
    await home.engine.archive(id, false);
    await home.engine.close();
    await stopService(home.stateDir);
    home.engine = await connectQuietPi(home);
    expect(await home.engine.getSession(id)).toMatchObject({ visibility: "hidden", archived: false });

    await home.engine.setVisibility(id, "listed");
    expect(await readFile(join(home.stateDir, "marks.json"), "utf8")).not.toContain(id);
  },
  TEST_TIMEOUT_MS,
);

test("an entry written before visibility existed reads as listed", async () => {
  const oldStateDir = await mkdtemp(join(home.root, "old-state-"));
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
      while (isCreating) for (const { id } of (await home.engine.list({ workspace, visibility: "listed" })).items) seenListed.add(id);
    };
    const listers = Array.from({ length: 4 }, lister);
    const hidden: SessionId[] = [];
    for (let index = 0; index < 20; index++) {
      const session = await home.engine.createSession({ agent: EMPTY_AGENT, harness: PI_BARE, model: MODEL, workspace, visibility: "hidden" });
      hidden.push(session.id);
    }
    isCreating = false;
    await Promise.all(listers);
    expect(seenListed.size).toBe(150);
    expect(hidden.filter((id) => seenListed.has(id))).toEqual([]);
  },
  TEST_TIMEOUT_MS,
);
