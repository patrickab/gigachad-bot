// Moving a Pi session read-only and back: what its turns can write, and how they fail without bubblewrap.
import { beforeAll, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, symlink } from "node:fs/promises";
import { join } from "node:path";

import type { Engine, SessionId } from "harness-bridge";

import { EMPTY_AGENT } from "../../src/conformance/subject";
import { stopService } from "../../src/pi/client";
import {
  busyUntilAborted,
  fakePiPrompt,
  reply,
  writeFileToolCall,
} from "../support/fakePi";
import { connectFakePi, createFakeSession, pidsMatching } from "../support/piSessions";
import { usePi } from "../support/quietService";

const TEST_TIMEOUT_MS = 30_000;

const home = usePi({ service: "plain" });
let root: string;
let agentDir: string;
let engine: Engine;

beforeAll(() => {
  ({ root, agentDir, engine } = home);
});

async function newRepository(): Promise<string> {
  const repository = await mkdtemp(join(root, "repository-"));
  await mkdir(join(repository, ".git"));
  return repository;
}

async function newSession(on: Engine, workspace: string): Promise<SessionId> {
  return createFakeSession(on, { agent: EMPTY_AGENT, workspace });
}

// Each call needs a path of its own.
async function canWrite(session: SessionId, path: string): Promise<boolean> {
  const text = fakePiPrompt(writeFileToolCall(path, "written"), reply("done"));
  await engine.awaitTurn(await engine.send(session, { message: [{ type: "text", text }] }));
  return existsSync(path);
}

test(
  "a read-only session writes neither into its folder nor its .git, but beside it, until a normal move",
  async () => {
    const repository = await newRepository();
    const session = await newSession(engine, repository);
    expect(await engine.getSession(session)).toMatchObject({ isReadOnly: false });
    expect(await canWrite(session, join(repository, "before.txt"))).toBe(true);

    expect(await engine.moveSession(session, repository, { readOnly: true })).toMatchObject({
      workspace: repository,
      isReadOnly: true,
    });
    expect(await canWrite(session, join(repository, "file.txt"))).toBe(false);
    expect(await canWrite(session, join(repository, ".git", "file.txt"))).toBe(false);
    expect(await canWrite(session, `${repository}-beside.txt`)).toBe(true);

    expect(await engine.moveSession(session, repository)).toMatchObject({ isReadOnly: false });
    expect(await canWrite(session, join(repository, "after.txt"))).toBe(true);
  },
  TEST_TIMEOUT_MS,
);

test(
  "a folder reached through a symlink is read-only as well",
  async () => {
    const repository = await newRepository();
    const link = `${repository}-link`;
    await symlink(repository, link);
    const session = await newSession(engine, repository);
    await engine.moveSession(session, link, { readOnly: true });
    expect(await canWrite(session, join(link, "through-link.txt"))).toBe(false);
    expect(await canWrite(session, join(repository, "direct.txt"))).toBe(false);
    expect(await canWrite(session, `${repository}-beside.txt`)).toBe(true);
  },
  TEST_TIMEOUT_MS,
);

test(
  "a fork of a read-only session is read-only",
  async () => {
    const repository = await newRepository();
    const session = await newSession(engine, repository);
    await engine.moveSession(session, repository, { readOnly: true });
    const fork = await engine.fork(session);
    expect(fork).toMatchObject({ workspace: repository, isReadOnly: true });
    expect(await canWrite(fork.id, join(repository, "fork.txt"))).toBe(false);
    expect(await canWrite(fork.id, `${repository}-beside.txt`)).toBe(true);
  },
  TEST_TIMEOUT_MS,
);

test(
  "a killed bubblewrap takes its Pi with it, so the session's next turn runs",
  async () => {
    const repository = await newRepository();
    const session = await newSession(engine, repository);
    await engine.moveSession(session, repository, { readOnly: true });
    const text = fakePiPrompt(busyUntilAborted());
    const turn = await engine.send(session, { message: [{ type: "text", text }] });
    const [bubblewrapPid] = await pidsMatching(`^bwrap .*${session}`);
    process.kill(bubblewrapPid!, "SIGKILL");
    expect(await engine.awaitTurn(turn)).toMatchObject({ status: "failed" });
    // A Pi left behind would count as one open elsewhere and refuse this turn.
    expect(await canWrite(session, `${repository}-beside.txt`)).toBe(true);
  },
  TEST_TIMEOUT_MS,
);

async function withEngineLackingBubblewrap(work: (engine: Engine) => Promise<void>): Promise<void> {
  const programs = join(root, "programs");
  await mkdir(programs);
  await symlink(Bun.which("env")!, join(programs, "env"));
  const ownStateDir = join(root, "state-without-bubblewrap");
  const originalPath = process.env.PATH;
  process.env.PATH = programs;
  // The service keeps the environment of the client that starts it.
  const connecting = connectFakePi({ agentDir, stateDir: ownStateDir });
  const ownEngine = await connecting.finally(() => (process.env.PATH = originalPath));
  try {
    await work(ownEngine);
  } finally {
    await ownEngine.close();
    await stopService(ownStateDir);
  }
}

test(
  "without bubblewrap a read-only session's turn fails naming it, and nothing runs",
  () =>
    withEngineLackingBubblewrap(async (engineLackingBubblewrap) => {
      const repository = await newRepository();
      const session = await newSession(engineLackingBubblewrap, repository);
      await engineLackingBubblewrap.moveSession(session, repository, { readOnly: true });
      const beside = `${repository}-beside.txt`;
      const text = fakePiPrompt(writeFileToolCall(beside, "written"), reply("done"));
      const sending = engineLackingBubblewrap.send(session, { message: [{ type: "text", text }] });
      await expect(sending).rejects.toMatchObject({ code: "unavailable", message: expect.stringContaining("bubblewrap") });
      expect(existsSync(beside)).toBe(false);
    }),
  TEST_TIMEOUT_MS,
);
