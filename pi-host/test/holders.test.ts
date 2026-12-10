/** Holder markers: the reader `sessionHolder` and its contract with the `session-holder` extension (M28). */
import { afterAll, afterEach, beforeAll, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import sessionHolderExtension from "../extensions/session-holder.ts";
import { endSessionHolder, holdersDir, sessionHolder } from "../src/host/local/holders.ts";
import { processStartIdentity } from "../src/supervisor/process-identity.ts";

const root = mkdtempSync(join(tmpdir(), "pi-host-holders-"));
const agentDir = join(root, "agent");
const savedAgentDir = process.env.PI_CODING_AGENT_DIR;
const sessionA = join(root, "2026-01-01T00-00-00-000Z_a.jsonl");
const sessionB = join(root, "2026-01-01T00-00-00-000Z_b.jsonl");
const linkToA = join(root, "link-to-a.jsonl");

beforeAll(() => {
  process.env.PI_CODING_AGENT_DIR = agentDir;
  writeFileSync(sessionA, "");
  writeFileSync(sessionB, "");
  symlinkSync(sessionA, linkToA);
});

afterEach(() => rmSync(holdersDir(), { recursive: true, force: true }));

afterAll(() => {
  if (savedAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
  else process.env.PI_CODING_AGENT_DIR = savedAgentDir;
  rmSync(root, { recursive: true, force: true });
});

function writeMarker(name: string, content: string): string {
  mkdirSync(holdersDir(), { recursive: true });
  const path = join(holdersDir(), name);
  writeFileSync(path, content);
  return path;
}

async function deadPid(): Promise<number> {
  const child = Bun.spawn(["true"]);
  await child.exited;
  return child.pid;
}

describe("sessionHolder", () => {
  test("a live marker holds its session file, also through a symlink, and no other", async () => {
    const start = await processStartIdentity(process.pid);
    writeMarker(`${process.pid}.json`, JSON.stringify({ pid: process.pid, start, sessionFile: sessionA }));
    const cases: [string, { pid: number; running: undefined } | undefined][] = [
      [sessionA, { pid: process.pid, running: undefined }],
      [linkToA, { pid: process.pid, running: undefined }],
      [sessionB, undefined],
    ];
    for (const [asked, expected] of cases) expect(await sessionHolder(asked)).toEqual(expected);
  });

  test("a marker of a dead pid or another start identity is stale and removed", async () => {
    const pid = await deadPid();
    const dead = writeMarker(`${pid}.json`, JSON.stringify({ pid, start: "linux:x:1", sessionFile: sessionA }));
    const reused = writeMarker(
      `${process.pid}.json`,
      JSON.stringify({ pid: process.pid, start: "linux:other-boot:1", sessionFile: sessionA }),
    );
    expect(await sessionHolder(sessionA)).toBeUndefined();
    expect([existsSync(dead), existsSync(reused)]).toEqual([false, false]);
  });

  test("a malformed marker and a missing directory hold nothing", async () => {
    expect(await sessionHolder(sessionA)).toBeUndefined();
    writeMarker("123.json", "not json");
    expect(await sessionHolder(sessionA)).toBeUndefined();
  });
});

describe("endSessionHolder", () => {
  /** A process that ignores nothing: SIGTERM ends it, as it ends an idle Pi. */
  async function holderProcess(running: boolean | undefined): Promise<{ pid: number; exited: Promise<number> }> {
    const child = Bun.spawn(["sleep", "30"]);
    const start = await processStartIdentity(child.pid);
    writeMarker(`${child.pid}.json`, JSON.stringify({ pid: child.pid, start, sessionFile: sessionA, running }));
    return { pid: child.pid, exited: child.exited };
  }

  test("an idle holder is ended and the session is free", async () => {
    const holder = await holderProcess(false);
    expect(await endSessionHolder(sessionA, 5000)).toBe("ended");
    await holder.exited;
    expect(await sessionHolder(sessionA)).toBeUndefined();
  });

  test("a holder in a turn, or one whose marker does not say, stays", async () => {
    for (const [running, outcome] of [[true, "running"], [undefined, "unknown"]] as const) {
      const holder = await holderProcess(running);
      expect(await endSessionHolder(sessionA, 5000)).toBe(outcome);
      expect((await sessionHolder(sessionA))?.pid).toBe(holder.pid);
      process.kill(holder.pid, "SIGKILL");
      await holder.exited;
      rmSync(holdersDir(), { recursive: true, force: true });
    }
  });

  test("a pi-host's own child is no holder, whatever its marker says", async () => {
    const child = Bun.spawn(["sleep", "30"], { env: { ...process.env, PI_GATEWAY_URL: "http://127.0.0.1:1/v1" } });
    writeMarker(`${child.pid}.json`, JSON.stringify({ pid: child.pid, start: await processStartIdentity(child.pid), sessionFile: sessionA, running: false }));
    expect(await sessionHolder(sessionA)).toBeUndefined();
    expect(await endSessionHolder(sessionA, 1000)).toBe("none");
    expect(child.killed).toBe(false);
    child.kill("SIGKILL");
    await child.exited;
  });

  test("no holder is none", async () => {
    expect(await endSessionHolder(sessionA, 5000)).toBe("none");
  });
});

describe("session-holder extension", () => {
  type Handler = (event: unknown, ctx: unknown) => unknown;
  const handlers = new Map<string, Handler>();
  const markerPath = () => join(holdersDir(), `${process.pid}.json`);

  beforeAll(() => {
    const fakePi = { on: (event: string, handler: Handler) => void handlers.set(event, handler) };
    sessionHolderExtension(fakePi as never);
  });

  function sessionStart(sessionFile: string | undefined): void {
    handlers.get("session_start")!({ type: "session_start", reason: "startup" }, { sessionManager: { getSessionFile: () => sessionFile } });
  }

  function sessionShutdown(): void {
    handlers.get("session_shutdown")!({ type: "session_shutdown" }, {});
  }

  test("session_start writes a marker the reader sees as live", async () => {
    sessionStart(sessionA);
    const marker = JSON.parse(readFileSync(markerPath(), "utf8"));
    expect(marker).toEqual({ pid: process.pid, start: await processStartIdentity(process.pid), sessionFile: sessionA, running: false });
    expect(await sessionHolder(sessionA)).toEqual({ pid: process.pid, running: false });
  });

  test("the marker says running from agent_start until agent_settled, not until agent_end", async () => {
    sessionStart(sessionA);
    handlers.get("agent_start")!({ type: "agent_start" }, {});
    expect(await sessionHolder(sessionA)).toEqual({ pid: process.pid, running: true });
    expect(handlers.has("agent_end")).toBe(false);
    handlers.get("agent_settled")!({ type: "agent_settled" }, {});
    expect(await sessionHolder(sessionA)).toEqual({ pid: process.pid, running: false });
  });

  test("session_shutdown removes the marker", async () => {
    sessionStart(sessionA);
    sessionShutdown();
    expect(existsSync(markerPath())).toBe(false);
    expect(await sessionHolder(sessionA)).toBeUndefined();
  });

  test("a switch inside one pi leaves a marker naming the new session only", async () => {
    sessionStart(sessionA);
    sessionShutdown();
    sessionStart(sessionB);
    expect(readdirSync(holdersDir())).toEqual([`${process.pid}.json`]);
    expect(JSON.parse(readFileSync(markerPath(), "utf8")).sessionFile).toBe(sessionB);
    expect(await sessionHolder(sessionA)).toBeUndefined();
  });

  test("an ephemeral session leaves no marker", () => {
    sessionStart(sessionA);
    sessionStart(undefined);
    expect(existsSync(markerPath())).toBe(false);
  });
});
