/** Spare `coding` children (`supervisor/spares.ts`) on the fake `pi` fixture, and `LocalHost.spawnSetup`. */
import { afterAll, afterEach, beforeEach, expect, test } from "bun:test";
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  readlinkSync,
  rmSync,
  utimesSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Server } from "bun";
import { LocalHost } from "../src/host/local/index.ts";
import { cwdDirName } from "../src/host/local/paths.ts";
import { startServer } from "../src/server.ts";
import type { SupervisorHost } from "../src/supervisor/host.ts";
import { createSupervisor, type SocketData } from "../src/supervisor/index.ts";
import type { LiveSession } from "../src/supervisor/session.ts";

const TOKEN = "test-token";
const HOUR_MS = 60 * 60 * 1000;
const FAKE_PI_SCRIPT = join(import.meta.dir, "fixtures", "fake-pi.ts");
const root = mkdtempSync(join(tmpdir(), "pi-host-spares-"));
const savedAgentDir = process.env.PI_CODING_AGENT_DIR;
const fakePi = join(root, "pi");
writeFileSync(fakePi, `#!/bin/sh\nexec "${process.execPath}" "${FAKE_PI_SCRIPT}" "$@"\n`);
chmodSync(fakePi, 0o755);

let testRoot = "";
let agentDir = "";
let extensionsDir = "";
let supervisor: SupervisorHost | undefined;
let server: Server<SocketData> | undefined;

beforeEach(() => {
  testRoot = mkdtempSync(join(root, "case-"));
  agentDir = join(testRoot, "agent");
  extensionsDir = join(testRoot, "extensions");
  mkdirSync(join(agentDir, "sessions"), { recursive: true });
  mkdirSync(extensionsDir);
  process.env.PI_CODING_AGENT_DIR = agentDir;
});

afterEach(async () => {
  await supervisor?.shutdown();
  server?.stop(true);
  supervisor = undefined;
  server = undefined;
  await until(() => (fakePiPids(testRoot).length === 0 ? true : undefined));
});

afterAll(() => {
  if (savedAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
  else process.env.PI_CODING_AGENT_DIR = savedAgentDir;
  rmSync(root, { recursive: true, force: true });
});

async function until<T>(probe: () => T | undefined | Promise<T | undefined>, timeoutMs = 20_000): Promise<T> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const value = await probe();
    if (value !== undefined) return value;
    await Bun.sleep(20);
  }
  throw new Error("timed out");
}

function workdir(name: string): string {
  const path = join(testRoot, "work", name);
  mkdirSync(path, { recursive: true });
  return path;
}

/** Pids of fake pi processes running in a directory under `under`. */
function fakePiPids(under: string): number[] {
  return readdirSync("/proc")
    .filter((entry) => /^\d+$/.test(entry))
    .filter((pid) => {
      try {
        const isFakePi = readFileSync(`/proc/${pid}/cmdline`, "utf8").includes(FAKE_PI_SCRIPT);
        return isFakePi && readlinkSync(`/proc/${pid}/cwd`).startsWith(under);
      } catch {
        return false;
      }
    })
    .map(Number);
}

/** Every session file and sidecar under the sessions root. */
function sessionFiles(): string[] {
  return readdirSync(join(agentDir, "sessions"), { recursive: true, encoding: "utf8" }).filter(
    (path) => path.endsWith(".jsonl") || path.endsWith(".gigachad.json"),
  );
}

/** A session file in `cwd`'s session dir modified `ageMs` ago; `document` also writes its profile sidecar. */
function seedSession(cwd: string, ageMs: number, profile: "coding" | "document" = "coding"): string {
  const sessionId = crypto.randomUUID();
  const dir = join(agentDir, "sessions", cwdDirName(cwd));
  mkdirSync(dir, { recursive: true });
  const sessionPath = join(dir, `2026-11-19T10-00-00-000Z_${sessionId}.jsonl`);
  const header = { type: "session", version: 3, id: sessionId, timestamp: new Date().toISOString(), cwd };
  writeFileSync(sessionPath, `${JSON.stringify(header)}\n`);
  if (profile === "document") {
    writeFileSync(`${sessionPath}.gigachad.json`, JSON.stringify({ revision: 0, pinned: false, data: {}, profile }));
  }
  const modified = new Date(Date.now() - ageMs);
  utimesSync(sessionPath, modified, modified);
  return sessionPath;
}

async function startSupervisor(idleMs = 3_600_000): Promise<SupervisorHost> {
  supervisor = (await createSupervisor({
    piBin: fakePi,
    idleMs,
    isPinned: async () => false,
    extensionsDir,
    gatewayTokenPath: join(testRoot, "gateway.token"),
  })) as SupervisorHost;
  server = startServer({ hostname: "127.0.0.1", port: 0, tokens: { full: TOKEN, gateway: "gateway-token" }, supervisor });
  return supervisor;
}

async function api(path: string, init: RequestInit = {}): Promise<{ status: number; body: any }> {
  const response = await fetch(`http://127.0.0.1:${server!.port}${path}`, {
    ...init,
    headers: { authorization: `Bearer ${TOKEN}`, "content-type": "application/json" },
  });
  return { status: response.status, body: await response.json().catch(() => undefined) };
}

function startSession(body: object): Promise<{ status: number; body: any }> {
  return api("/sessions", { method: "POST", body: JSON.stringify({ profile: "coding", resume: null, ...body }) });
}

/** The spare held for `cwd`, waited for. */
function heldSpare(host: SupervisorHost, cwd: string, other?: string): Promise<string> {
  return until(() => host.spares.held().find((spare) => spare.cwd === cwd && spare.sessionId !== other)?.sessionId);
}

function liveSession(host: SupervisorHost, sessionId: string): LiveSession {
  return (host as unknown as { byId: Map<string, LiveSession> }).byId.get(sessionId)!;
}

test("spawnSetup changes with each input of a coding child and only then", async () => {
  const parent = workdir("parent");
  const cwd = workdir("parent/child");
  const host = new LocalHost({
    piBin: fakePi,
    extraChildEnv: [],
    extensionsDir,
    agentSandboxBin: "agent-sandbox",
    sandboxProfile: "test",
    gatewayPort: 0,
    gatewayTokenPath: join(testRoot, "gateway.token"),
  });
  mkdirSync(join(cwd, ".pi"));
  const changes = [
    () => writeFileSync(join(agentDir, "AGENTS.md"), "agent rules"),
    () => writeFileSync(join(parent, "CLAUDE.md"), ""),
    () => writeFileSync(join(cwd, ".pi", "APPEND_SYSTEM.md"), "append"),
    () => writeFileSync(join(extensionsDir, "exclude.json"), '["nothing"]'),
    () => writeFileSync(join(extensionsDir, "added.ts"), ""),
  ];
  let digest = await host.spawnSetup(cwd);
  expect(await host.spawnSetup(cwd)).toBe(digest);
  for (const change of changes) {
    change();
    const next = await host.spawnSetup(cwd);
    expect(next).not.toBe(digest);
    expect(await host.spawnSetup(cwd)).toBe(next);
    digest = next;
  }
});

test("a coding child is marked as a session a person drives (PI_USER_SESSION)", async () => {
  const printEnv = join(testRoot, "print-env.sh");
  writeFileSync(printEnv, '#!/bin/sh\nprintf "%s" "$PI_USER_SESSION"\n');
  chmodSync(printEnv, 0o755);
  writeFileSync(join(testRoot, "gateway.token"), "gw\n");
  const host = new LocalHost({
    piBin: printEnv,
    extraChildEnv: [],
    extensionsDir,
    agentSandboxBin: "agent-sandbox",
    sandboxProfile: "test",
    gatewayPort: 0,
    gatewayTokenPath: join(testRoot, "gateway.token"),
  });
  const child = await host.spawn({ profile: "coding", cwd: workdir("marked"), piArgs: [] });
  expect(await new Response(child.stdout as ReadableStream).text()).toBe("1");
});

test("the first sync holds a spare only for recent coding directories, unseen by health and listing", async () => {
  const dirA = workdir("a");
  const dirD = workdir("d");
  seedSession(dirA, HOUR_MS);
  seedSession(workdir("b"), 30 * HOUR_MS);
  seedSession(workdir("c"), HOUR_MS, "document");
  seedSession(dirD, HOUR_MS);
  rmSync(dirD, { recursive: true });
  const filesBefore = sessionFiles().sort();
  const host = await startSupervisor();
  const listedBefore = (await api("/sessions")).body;

  host.startSpares();
  await heldSpare(host, dirA);
  await host.spares.sync();

  expect(host.spares.held().map((spare) => spare.cwd)).toEqual([dirA]);
  expect((await api("/health")).body.sessions).toEqual([]);
  expect((await api("/sessions")).body).toEqual(listedBefore);
  expect(sessionFiles().sort()).toEqual(filesBefore);
});

test("a new coding session takes the spare with the requested model and thinking, then a new spare starts", async () => {
  const dirA = workdir("a");
  seedSession(dirA, HOUR_MS);
  const host = await startSupervisor();
  host.startSpares();
  const spareId = await heldSpare(host, dirA);

  const started = await startSession({ cwd: dirA, model: { provider: "faux", id: "faux-2" }, thinking: "high" });

  expect(started.status).toBe(200);
  expect(started.body.session.sessionId).toBe(spareId);
  const state = await liveSession(host, spareId).requestAsync({ type: "get_state" });
  expect(state.data).toMatchObject({ model: { provider: "faux", id: "faux-2" }, thinkingLevel: "high" });
  expect((await api("/health")).body.sessions.map((session: { sessionId: string }) => session.sessionId)).toEqual([spareId]);
  expect(await heldSpare(host, dirA, spareId)).not.toBe(spareId);
});

test("a spare whose setup changed is closed and the session starts cold", async () => {
  const dirA = workdir("a");
  seedSession(dirA, HOUR_MS);
  const host = await startSupervisor();
  host.startSpares();
  const spareId = await heldSpare(host, dirA);
  const [sparePid] = fakePiPids(dirA);
  writeFileSync(join(dirA, "AGENTS.md"), "new rules");

  const started = await startSession({ cwd: dirA });

  expect(started.status).toBe(200);
  const sessionId = started.body.session.sessionId;
  expect(sessionId).not.toBe(spareId);
  await until(() => (existsSync(`/proc/${sparePid}`) ? undefined : true));
  const nextSpare = await heldSpare(host, dirA, spareId);
  expect(nextSpare).not.toBe(sessionId);
});

test("document starts and resumes leave the spare alone", async () => {
  const dirA = workdir("a");
  const existing = seedSession(dirA, HOUR_MS);
  const host = await startSupervisor();
  host.startSpares();
  const spareId = await heldSpare(host, dirA);

  const document = await startSession({ cwd: dirA, profile: "document", systemPrompt: "You edit one file." });
  const resumed = await startSession({ cwd: dirA, resume: { sessionPath: existing } });

  expect(document.status).toBe(200);
  expect(resumed.status).toBe(200);
  expect([document.body.session.sessionId, resumed.body.session.sessionId]).not.toContain(spareId);
  expect(host.spares.held()).toEqual([{ cwd: dirA, sessionId: spareId }]);
});

test("eviction leaves spares, sync follows the recent directories, shutdown stops every spare", async () => {
  const dirA = workdir("a");
  const dirE = workdir("e");
  const sessionA = seedSession(dirA, HOUR_MS);
  seedSession(dirE, HOUR_MS);
  const host = await startSupervisor(50);
  host.startSpares();
  await heldSpare(host, dirA);
  await heldSpare(host, dirE);
  await host.spares.sync();
  const [sparePidA] = fakePiPids(dirA);

  await host.evictIdle(Date.now() + HOUR_MS);
  expect(host.spares.held().map((spare) => spare.cwd).sort()).toEqual([dirA, dirE]);

  const now = Date.now();
  const modifiedA = new Date(now - 25 * HOUR_MS);
  utimesSync(sessionA, modifiedA, modifiedA);
  const dirF = workdir("f");
  seedSession(dirF, HOUR_MS);
  await host.spares.sync(now);

  expect(host.spares.held().map((spare) => spare.cwd).sort()).toEqual([dirE, dirF]);
  await until(() => (existsSync(`/proc/${sparePidA}`) ? undefined : true));

  await host.shutdown();
  await until(() => (fakePiPids(testRoot).length === 0 ? true : undefined));
});
