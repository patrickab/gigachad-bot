/**
 * Test support for the `terminal` tool (src/tools/process.ts): a tool server over it with fake `ToolDeps`, its own tmux
 * socket and state directory, reached through MCP. Used by the terminal test files.
 * - Every test file using it runs `afterEach(cleanUpTerminals)`: it kills the tmux server and removes the directories,
 *   so no process outlives a test
 */
import { spawnSync } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createProcessTools, type ProcessTools } from "../../src/tools/process";
import { fakeToolDeps, startToolServer, type FakeToolDeps, type TestToolServer, type ToolDepsOverrides } from "../support/toolServer";

export const POLL_INTERVAL_MS = 100;
const WAIT_TIMEOUT_MS = 10_000;
const WAIT_STEP_MS = 50;

export type TerminalHarness = {
  deps: FakeToolDeps;
  processTools: ProcessTools;
  server: TestToolServer;
  stateDirectory: string;
  tmuxSocketPath: string;
  workspace: string;
};

const cleanups: (() => Promise<void>)[] = [];

export async function cleanUpTerminals(): Promise<void> {
  for (const cleanup of cleanups.splice(0).reverse()) await cleanup();
}

/** Registers `cleanup` to run at the next `cleanUpTerminals`. */
export function onCleanUp(cleanup: () => Promise<void>): void {
  cleanups.push(cleanup);
}

export async function startTerminal(overrides: ToolDepsOverrides = {}): Promise<TerminalHarness> {
  const root = await mkdtemp(join(tmpdir(), "terminal-test-"));
  const stateDirectory = join(root, "state");
  const workspace = join(root, "workspace");
  await Bun.write(join(workspace, ".keep"), "");
  const tmuxSocketPath = join(root, "tmux.sock");
  onCleanUp(async () => {
    spawnSync("tmux", ["-S", tmuxSocketPath, "kill-server"]);
    await rm(root, { recursive: true, force: true });
  });
  const deps = fakeToolDeps({ sessionWorkspace: async () => workspace, ...overrides });
  const options = { stateDirectory, tmuxSocketPath, pollIntervalMs: POLL_INTERVAL_MS, isolateFromService: false };
  const processTools = createProcessTools(deps, options);
  onCleanUp(async () => processTools.close());
  const server = await startToolServer({ tools: processTools.tools });
  onCleanUp(() => server.close());
  return { deps, processTools, server, stateDirectory, tmuxSocketPath, workspace };
}

export async function waitFor<T>(what: string, probe: () => T | undefined | Promise<T | undefined>): Promise<T> {
  const deadline = Date.now() + WAIT_TIMEOUT_MS;
  while (Date.now() < deadline) {
    const value = await probe();
    if (value !== undefined && value !== false) return value;
    await Bun.sleep(WAIT_STEP_MS);
  }
  throw new Error(`timed out waiting for ${what}`);
}

export async function callTerminal(harness: TerminalHarness, args: Parameters<TestToolServer["callTool"]>[1]) {
  return harness.server.callTool("terminal", args);
}

export async function logContaining(harness: TerminalHarness, name: string, text: string): Promise<string> {
  return waitFor(`"${text}" in the log of ${name}`, async () => {
    const result = await callTerminal(harness, { op: "logs", name });
    return result.text.includes(text) ? result.text : undefined;
  });
}
