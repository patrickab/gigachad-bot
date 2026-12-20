/**
 * The `terminal` tool (contract gigachad-tool-server) through the MCP endpoint: its ops, exit and notify wakes, and
 * secrets injected by name and masked everywhere. Hermetic: a tmux socket and state directory per test, the tmux
 * server killed afterwards, so no process outlives a test.
 */
import { afterEach, describe, expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import { mkdtemp, readFile, readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { SessionId } from "harness-bridge";
import { createProcessTools, type ProcessTools } from "../../src/tools/process";
import { fakeToolDeps, startToolServer, TEST_ROLE, TEST_SESSION, type FakeToolDeps, type TestToolServer, type ToolDepsOverrides } from "../support/toolServer";

const POLL_INTERVAL_MS = 100;
const WAIT_TIMEOUT_MS = 10_000;
const WAIT_STEP_MS = 50;

type Harness = { deps: FakeToolDeps; processTools: ProcessTools; server: TestToolServer; stateDirectory: string; workspace: string };

const cleanups: (() => Promise<void>)[] = [];

afterEach(async () => {
  for (const cleanup of cleanups.splice(0).reverse()) await cleanup();
});

async function startTerminal(overrides: ToolDepsOverrides = {}): Promise<Harness> {
  const root = await mkdtemp(join(tmpdir(), "terminal-test-"));
  const stateDirectory = join(root, "state");
  const workspace = join(root, "workspace");
  await Bun.write(join(workspace, ".keep"), "");
  const tmuxSocketPath = join(root, "tmux.sock");
  cleanups.push(async () => {
    spawnSync("tmux", ["-S", tmuxSocketPath, "kill-server"]);
    await rm(root, { recursive: true, force: true });
  });
  const deps = fakeToolDeps({ sessionWorkspace: async () => workspace, ...overrides });
  const options = { stateDirectory, tmuxSocketPath, pollIntervalMs: POLL_INTERVAL_MS, isolateFromService: false };
  const processTools = createProcessTools(deps, options);
  cleanups.push(async () => processTools.close());
  const server = await startToolServer({ tools: processTools.tools });
  cleanups.push(() => server.close());
  return { deps, processTools, server, stateDirectory, workspace };
}

async function waitFor<T>(what: string, probe: () => T | undefined | Promise<T | undefined>): Promise<T> {
  const deadline = Date.now() + WAIT_TIMEOUT_MS;
  while (Date.now() < deadline) {
    const value = await probe();
    if (value !== undefined && value !== false) return value;
    await Bun.sleep(WAIT_STEP_MS);
  }
  throw new Error(`timed out waiting for ${what}`);
}

async function call(harness: Harness, args: Parameters<TestToolServer["callTool"]>[1]) {
  return harness.server.callTool("terminal", args);
}

async function logContaining(harness: Harness, name: string, text: string): Promise<string> {
  return waitFor(`"${text}" in the log of ${name}`, async () => {
    const result = await call(harness, { op: "logs", name });
    return result.text.includes(text) ? result.text : undefined;
  });
}

describe("terminal", () => {
  test("is listed by the server", async () => {
    const harness = await startTerminal();
    expect((await harness.server.listTools()).map((tool) => tool.name)).toEqual(["terminal"]);
  });

  test("start, logs, send, keys, list and stop run a process in the session's workspace", async () => {
    const harness = await startTerminal();
    const started = await call(harness, { op: "start", name: "repl", command: 'pwd; while read line; do echo "got $line"; done' });
    expect(started.isError).toBe(false);

    expect(await logContaining(harness, "repl", harness.workspace)).toContain(harness.workspace);
    expect((await call(harness, { op: "send", name: "repl", text: "hello" })).text).toBe("sent");
    await logContaining(harness, "repl", "got hello");
    expect((await call(harness, { op: "logs", name: "repl", grep: "^GOT", lines: 5 })).text).toBe("got hello");
    expect((await call(harness, { op: "list" })).text).toMatch(/^agent-repl\trunning\t/);

    const interrupted = await call(harness, { op: "start", name: "sleeper", command: "echo sleeping; sleep 100" });
    expect(interrupted.isError).toBe(false);
    await logContaining(harness, "sleeper", "sleeping");
    expect((await call(harness, { op: "keys", name: "sleeper", text: "C-c" })).text).toBe("sent");
    const wake = await waitFor("the interrupted process's wake", () => harness.deps.wakes.find(({ line }) => line.includes("agent-sleeper")));
    expect(wake.line).toContain("exited 130");

    const stopped = await call(harness, { op: "stop", name: "repl" });
    expect(stopped.text).toContain("agent-repl");
    expect(stopped.text).toContain("got hello");
    expect((await call(harness, { op: "list" })).text).not.toMatch(/agent-repl\trunning/);
    expect((await call(harness, { op: "logs", name: "repl", grep: "got" })).text).toBe("got hello");
    await harness.processTools.poll();
    expect(harness.deps.wakes.filter(({ line }) => line.includes("agent-repl"))).toEqual([]);
  });

  test("an exit wakes the owning session once with one line and publishes the tail as UI-only, also across a restart", async () => {
    const harness = await startTerminal();
    await call(harness, { op: "start", name: "job", command: "echo first output; exit 3" });

    const wake = await waitFor("the exit wake", () => harness.deps.wakes[0]);
    expect(wake.session).toBe(TEST_SESSION);
    expect(wake.line).toContain("agent-job exited 3");
    expect(wake.line).not.toContain("first output");
    expect(wake.line).not.toContain("\n");
    const [part] = harness.deps.publishedUiOnly;
    expect(part).toMatchObject({ session: TEST_SESSION, role: TEST_ROLE, tool: "terminal" });
    expect(JSON.stringify(part!.content)).toContain("first output");

    harness.processTools.close();
    const restarted = createProcessTools(harness.deps, {
      stateDirectory: harness.stateDirectory,
      tmuxSocketPath: join(harness.stateDirectory, "unused-tmux.sock"),
      pollIntervalMs: POLL_INTERVAL_MS,
      isolateFromService: false,
    });
    cleanups.push(async () => restarted.close());
    await restarted.poll();
    expect(harness.deps.wakes).toHaveLength(1);
  });

  test("a line matching notify wakes the session while the process runs", async () => {
    const harness = await startTerminal();
    await call(harness, { op: "start", name: "server", command: "echo Listening on 1234; sleep 100", notify: "listening" });
    const wake = await waitFor("the notify wake", () => harness.deps.wakes[0]);
    expect(wake.line).toContain("agent-server");
    expect(wake.line).toContain("still running");
    expect(wake.line).not.toContain("1234");
    await call(harness, { op: "stop", name: "server" });
  });

  test("a process gets the child allowlist, not pi-host's tokens and keys", async () => {
    process.env.GIGACHAD_TOOLS_TOKEN = "tools-token-must-not-leak";
    cleanups.push(async () => {
      delete process.env.GIGACHAD_TOOLS_TOKEN;
    });
    const harness = await startTerminal();
    await call(harness, { op: "start", name: "env", command: 'echo "home=$HOME"; env' });
    await waitFor("the exit wake", () => harness.deps.wakes[0]);
    const output = (await call(harness, { op: "logs", name: "env", lines: 1000 })).text;
    expect(output).toContain(`home=${process.env.HOME}`);
    expect(output).not.toContain("GIGACHAD_TOOLS_TOKEN");
  });

  test("a session without a workspace must give cwd", async () => {
    const harness = await startTerminal({ sessionWorkspace: async () => undefined });
    const refused = await call(harness, { op: "start", name: "job", command: "true" });
    expect(refused.isError).toBe(true);
    expect(refused.text).toContain("cwd");
    const started = await call(harness, { op: "start", name: "job", command: "pwd", cwd: harness.workspace });
    expect(started.isError).toBe(false);
    await logContaining(harness, "job", harness.workspace);
  });

  test("an allow-listed secret is injected by name and masked in the log on disk, logs, wake line and UI-only part", async () => {
    const secretValue = "s3cr3t-value-42";
    const resolveCalls: { session: SessionId; role: string; secret: string }[] = [];
    const harness = await startTerminal({
      secrets: {
        resolve: async (session, role, secret) => {
          resolveCalls.push({ session, role, secret });
          return secretValue;
        },
      },
    });
    const started = await call(harness, {
      op: "start",
      name: "deploy",
      command: 'echo "token is $API_TOKEN"; exit 0',
      notify: secretValue,
      secrets: { API_TOKEN: "DEPLOY_TOKEN" },
    });
    expect(started.isError).toBe(false);
    expect(resolveCalls).toEqual([{ session: TEST_SESSION, role: TEST_ROLE, secret: "DEPLOY_TOKEN" }]);

    const exitWake = await waitFor("the exit wake", () => harness.deps.wakes.find(({ line }) => line.includes("exited")));
    const logsResult = (await call(harness, { op: "logs", name: "deploy" })).text;
    const sessionFolder = (await readdir(harness.stateDirectory))[0]!;
    const logOnDisk = await readFile(join(harness.stateDirectory, sessionFolder, "deploy.log"), "utf8");
    const uiOnlyPart = JSON.stringify(harness.deps.publishedUiOnly);
    const everyWakeLine = harness.deps.wakes.map(({ line }) => line).join("\n");

    expect(exitWake.line).toContain("agent-deploy exited 0");
    for (const sent of [logOnDisk, logsResult, uiOnlyPart]) {
      expect(sent).toContain("token is [secret API_TOKEN]");
    }
    for (const sent of [logOnDisk, logsResult, uiOnlyPart, everyWakeLine]) {
      expect(sent).not.toContain(secretValue);
    }
  });
});
