// `moveSession` with `readOnly`, on the fake Pi's native mode started under the real bubblewrap, with throwaway agent and
// state dirs: the fake's `write` tool really writes, so each test looks at the files on disk.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, rm, symlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type { AgentDefinition, Engine, HarnessId, ModelId, SessionId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import {
  busyUntilAborted,
  FAKE_PI_MODEL,
  fakePiNativeCommand,
  fakePiPrompt,
  reply,
  writeFileToolCall,
} from "../support/fakePi";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TEST_TIMEOUT_MS = 30_000;

let root: string;
let agentDir: string;
let stateDir: string;
let engine: Engine;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-move-session-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  await mkdir(agentDir);
  engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

/** A fresh folder below `root` with a `.git` directory. */
async function newRepository(): Promise<string> {
  const repository = await mkdtemp(join(root, "repository-"));
  await mkdir(join(repository, ".git"));
  return repository;
}

async function newSession(on: Engine, workspace: string): Promise<SessionId> {
  return (await on.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace })).id;
}

/** Whether a turn of `session` that writes `path` leaves the file there; each call needs a path of its own. */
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

/** The pid of the bwrap that runs `session`'s Pi: the process the service started. */
async function bubblewrapPidOf(session: SessionId): Promise<number> {
  const { stdout } = await execFileAsync("pgrep", ["-f", `^bwrap .*${session}`]);
  return Number(stdout.trim());
}

test(
  "a killed bubblewrap takes its Pi with it, so the session's next turn runs",
  async () => {
    const repository = await newRepository();
    const session = await newSession(engine, repository);
    await engine.moveSession(session, repository, { readOnly: true });
    const text = fakePiPrompt(busyUntilAborted());
    const turn = await engine.send(session, { message: [{ type: "text", text }] });
    process.kill(await bubblewrapPidOf(session), "SIGKILL");
    expect(await engine.awaitTurn(turn)).toMatchObject({ status: "failed" });
    // A Pi left behind would count as one open elsewhere and refuse this turn.
    expect(await canWrite(session, `${repository}-beside.txt`)).toBe(true);
  },
  TEST_TIMEOUT_MS,
);

/** Runs `work` with an engine whose service finds `env` but no `bwrap` on its `PATH`. */
async function withEngineLackingBubblewrap(work: (engine: Engine) => Promise<void>): Promise<void> {
  const programs = join(root, "programs");
  await mkdir(programs);
  await symlink(Bun.which("env")!, join(programs, "env"));
  const ownStateDir = join(root, "state-without-bubblewrap");
  const originalPath = process.env.PATH;
  process.env.PATH = programs;
  // The service keeps the environment of the client that starts it.
  const connecting = connectPi({ agentDir, stateDir: ownStateDir, piCommand: fakePiNativeCommand() });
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
