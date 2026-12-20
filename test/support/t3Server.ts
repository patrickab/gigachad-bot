// Test rig: runs the t3 fork's headless server from its checkout for one test (file), as the fork's
// `docs/gigachad/engine.md` describes: setup step, serve, health poll, token, stop.
// - Temp base dir and temp HOME, a free loopback port, PATH limited to system dirs, telemetry off
// - Offline by default: outbound HTTPS goes to a closed port, so the fork's browser download fails and a preview
//   stream ends `unavailable` (4500); `allowsBrowserDownload` lifts that for an opt-in real-browser test
// - The server runs in its own process group; stop SIGTERMs that group by the PID captured at spawn,
//   escalates to SIGKILL after a grace period, and removes the temp dirs: nothing is left behind
// - The only place in this repository that names the fork checkout's path (env `T3_CHECKOUT`)
// - `openServerPreviewTab` makes a browser run for a thread from the test side (works offline: the tab is listed even
//   when its browser cannot start), for conformance subjects that cannot rely on the agent's download-needing tool
import { execFile, spawn, type ChildProcess } from "node:child_process";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import { openWire } from "../../src/t3/wire";

export const T3_CHECKOUT =
  process.env.T3_CHECKOUT ?? "/home/noob/git/worktrees/gigachad-t3code/t3-engine";

const NODE_VERSION = "node@26.14.0";
const SERVER_ENTRY = "apps/server/src/bin.ts";
const SETUP_ENTRY = "packages/gigachad-engine/src/setup.ts";
const FORK_INSTALL_COMMAND = "mise exec node@26.14.0 pnpm@12.26.0 -- pnpm install --frozen-lockfile";
const HEALTH_PATH = "/.well-known/t3/environment";
const TOKEN_LABEL = "harness-bridge-test";
// Only system directories: no harness CLI the host has installed elsewhere.
const SYSTEM_PATH = "/usr/bin:/bin";
/**
 * Sends the server's outbound HTTPS (e.g. the browser download) to a closed loopback port; loopback
 * traffic stays direct. Node's fetch honours the proxy variables only with `NODE_USE_ENV_PROXY`.
 */
const OFFLINE_HTTPS_ENVIRONMENT = {
  NODE_USE_ENV_PROXY: "1",
  HTTPS_PROXY: "http://127.0.0.1:1",
  NO_PROXY: "127.0.0.1,localhost",
};
const HEALTH_POLL_INTERVAL_MS = 100;
const START_TIMEOUT_MS = 60_000;
const STOP_GRACE_MS = 10_000;

const execFileAsync = promisify(execFile);

export interface T3Server {
  /** `http://127.0.0.1:<port>` */
  readonly url: string;
  /** A service token issued for this server's base dir. */
  readonly token: string;
  /** PID of the spawned server, also its process group id. */
  readonly pid: number;
  /** The server's temp `HOME`, where its harnesses keep their own files (e.g. Pi's `.pi/agent/sessions`). */
  readonly home: string;
  /** SIGTERMs the server's process group, waits for it and removes the temp dirs. Idempotent. */
  stop(): Promise<void>;
}

export interface T3ServerOptions {
  /** Keys merged into a provider instance's `config` before the start, by instance id (`pi-bare`, `claudeAgent`). */
  providerConfig?: Record<string, Record<string, unknown>>;
  /** Lets the fork download chrome-headless-shell for its browser on first use; default false: the download fails. */
  allowsBrowserDownload?: boolean;
}

/** Starts the fork's server and resolves once it is ready for RPCs, with its URL and a token. */
export async function startT3Server(options: T3ServerOptions = {}): Promise<T3Server> {
  const root = await mkdtemp(join(tmpdir(), "harness-bridge-t3-"));
  const baseDir = join(root, "base");
  const home = join(root, "home");
  await mkdir(home);
  const environment = {
    HOME: home,
    PATH: SYSTEM_PATH,
    T3CODE_TELEMETRY_ENABLED: "false",
    ...(options.allowsBrowserDownload ? {} : OFFLINE_HTTPS_ENVIRONMENT),
  };
  const node = await resolveNodeBinary();
  const runFork = (args: string[]) =>
    execFileAsync(node, args, { cwd: T3_CHECKOUT, env: environment });

  await writeProviderConfig(baseDir, options.providerConfig ?? {});
  await runFork([SETUP_ENTRY, "--base-dir", baseDir]).catch((error: { stderr?: string }) => {
    throw new Error(
      `The fork's setup step failed; prerequisite: \`${FORK_INSTALL_COMMAND}\` in ${T3_CHECKOUT}\n${error.stderr ?? String(error)}`,
    );
  });

  const port = await reserveLoopbackPort();
  const url = `http://127.0.0.1:${port}`;
  const server = spawn(
    node,
    [SERVER_ENTRY, "serve", "--host", "127.0.0.1", "--port", String(port), "--base-dir", baseDir],
    // stdout carries a pairing token on every start: discarded on purpose.
    { cwd: T3_CHECKOUT, env: environment, detached: true, stdio: ["ignore", "ignore", "inherit"] },
  );
  const pid = server.pid;
  if (pid === undefined) throw new Error(`Could not spawn the t3 server with ${node}`);
  const exited = new Promise<void>((resolve) => server.once("exit", () => resolve()));

  let isStopped = false;
  const stop = async () => {
    if (isStopped) return;
    isStopped = true;
    await stopProcessGroup(pid, exited);
    await rm(root, { recursive: true, force: true });
  };

  try {
    await waitUntilHealthy(url, server);
    const { stdout } = await runFork([
      SERVER_ENTRY, "auth", "session", "issue", "--base-dir", baseDir, "--token-only", "--label", TOKEN_LABEL,
    ]);
    const token = stdout.trim();
    if (token.length === 0) throw new Error("`auth session issue` printed no token");
    return { url, token, pid, home, stop };
  } catch (error) {
    await stop();
    throw error;
  }
}

/** Opens a server-runtime preview tab for thread `threadId` through the fork's `preview.open`, as the agent's tool would. */
export async function openServerPreviewTab(server: T3Server, threadId: string): Promise<void> {
  const wire = await openWire(server);
  try {
    await wire.call("preview.open", { threadId, runtime: "server" });
  } finally {
    wire.close();
  }
}

/** Whether a process or process group with this id still exists. */
export function isProcessAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

async function resolveNodeBinary(): Promise<string> {
  const { stdout } = await execFileAsync("mise", ["where", NODE_VERSION]);
  return join(stdout.trim(), "bin", "node");
}

/** Pre-writes instance `config` keys; the setup step keeps them and adds its own. */
async function writeProviderConfig(
  baseDir: string,
  providerConfig: Record<string, Record<string, unknown>>,
): Promise<void> {
  const providerInstances = Object.fromEntries(
    Object.entries(providerConfig).map(([instanceId, config]) => [instanceId, { config }]),
  );
  const userdataDir = join(baseDir, "userdata");
  await mkdir(userdataDir, { recursive: true });
  await writeFile(join(userdataDir, "settings.json"), JSON.stringify({ providerInstances }, null, 2));
}

function reserveLoopbackPort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const probe = createServer();
    probe.once("error", reject);
    probe.listen(0, "127.0.0.1", () => {
      const address = probe.address();
      const port = typeof address === "object" && address !== null ? address.port : 0;
      probe.close(() => resolve(port));
    });
  });
}

async function waitUntilHealthy(url: string, server: ChildProcess): Promise<void> {
  const deadline = Date.now() + START_TIMEOUT_MS;
  while (Date.now() < deadline) {
    if (server.exitCode !== null) {
      throw new Error(`The t3 server exited with code ${server.exitCode} at startup`);
    }
    const isReady = await fetch(`${url}${HEALTH_PATH}`).then(
      (response) => response.status === 200,
      () => false,
    );
    if (isReady) return;
    await Bun.sleep(HEALTH_POLL_INTERVAL_MS);
  }
  throw new Error(`The t3 server at ${url} was not ready within ${START_TIMEOUT_MS} ms`);
}

async function stopProcessGroup(pid: number, exited: Promise<void>): Promise<void> {
  signalGroup(pid, "SIGTERM");
  const isExitedInTime = await Promise.race([
    exited.then(() => true),
    Bun.sleep(STOP_GRACE_MS).then(() => false),
  ]);
  // Provider children share the group and may outlive the server itself.
  if (!isExitedInTime || isProcessAlive(-pid)) {
    signalGroup(pid, "SIGKILL");
    await exited;
  }
}

function signalGroup(pid: number, signal: NodeJS.Signals): void {
  try {
    process.kill(-pid, signal);
  } catch {
    // The group is already gone.
  }
}
