// Test rig: runs the t3 fork's headless server from its checkout for one test (file), as the fork's
// `docs/gigachad/engine.md` describes: setup step, serve, health poll, token, stop.
// - Temp base dir and temp HOME, a free loopback port, PATH limited to system dirs, telemetry off
// - Offline by default: outbound HTTPS goes to a closed port, so the fork's browser download fails and a preview
//   stream ends `unavailable` (4500); `allowsBrowserDownload` lifts that for an opt-in real-browser test
// - The server runs in its own process group; stop SIGTERMs that group by the PID captured at spawn,
//   escalates to SIGKILL after a grace period, and removes the temp dirs: nothing is left behind
// - The only place in this repository that names the fork checkout's path
// - Fork checkout: a detached worktree of the fork repository (env `T3_FORK_REPO`) at the commit in `t3-fork.pin`,
//   cached per commit under ~/.cache/harness-bridge/t3-fork and created (with the fork's install) on first start;
//   a lock dir beside it serialises creation across concurrent test processes. No fallback to another checkout
// - Env `T3_CHECKOUT` overrides the pinned checkout for local experiments; the rig then prints its path and commit once
// - `openServerPreviewTab` makes a browser run for a thread from the test side (works offline: the tab is listed even
//   when its browser cannot start), for conformance subjects that cannot rely on the agent's download-needing tool
// - `endIdleHarnessProcess` ends an idle thread's harness process over the wire, as the fork's idle close would
import { execFile, spawn, type ChildProcess } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:net";
import { homedir, tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { promisify } from "node:util";

import { openWire } from "../../src/t3/wire";

const PIN_PATH = join(import.meta.dir, "..", "..", "t3-fork.pin");
const DEFAULT_FORK_REPOSITORY = join(homedir(), "git", "gigachad-t3code");
const FORK_CACHE_DIR = join(homedir(), ".cache", "harness-bridge", "t3-fork");
const FORK_INSTALL_ARGV = ["mise", "exec", "node@26.14.0", "pnpm@12.26.0", "--", "pnpm", "install", "--frozen-lockfile"];
const FORK_INSTALL_COMMAND = FORK_INSTALL_ARGV.join(" ");
const FORK_INSTALL_MAX_OUTPUT_BYTES = 64 * 1024 * 1024;
const LOCK_POLL_INTERVAL_MS = 200;
const LOCK_TIMEOUT_MS = 15 * 60_000;
const COMMIT_SHA_PATTERN = /^[0-9a-f]{40}$/;

/** A detached worktree of the fork repository at one commit, created on demand. */
export interface PinnedFork {
  readonly repository: string;
  readonly commit: string;
  readonly checkoutPath: string;
  /** Run in the checkout when its `node_modules` is missing. */
  readonly installArgv: readonly string[];
}

const PINNED_COMMIT = readForkPin(PIN_PATH);
const PINNED_FORK: PinnedFork = {
  repository: process.env.T3_FORK_REPO ?? DEFAULT_FORK_REPOSITORY,
  commit: PINNED_COMMIT,
  checkoutPath: join(FORK_CACHE_DIR, PINNED_COMMIT),
  installArgv: FORK_INSTALL_ARGV,
};

/** The fork checkout the rig runs: env `T3_CHECKOUT` when set, else the pinned cache worktree. */
export const T3_CHECKOUT = process.env.T3_CHECKOUT ?? PINNED_FORK.checkoutPath;

const NODE_VERSION = "node@26.14.0";
const SERVER_ENTRY = "apps/server/src/bin.ts";
const SETUP_ENTRY = "packages/gigachad-engine/src/setup.ts";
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
  await prepareCheckout();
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

/**
 * Ends the harness process of the idle thread `threadId` through the fork's Force stop (`orchestration.forceStopThread`),
 * which releases the thread's provider session and so kills its process; the next run opens a new one.
 */
export async function endIdleHarnessProcess(server: T3Server, threadId: string): Promise<void> {
  const wire = await openWire(server);
  try {
    const { outcome } = await wire.call<{ outcome: string }>("orchestration.forceStopThread", { threadId });
    if (outcome !== "released") throw new Error(`Force stop of idle thread ${threadId} answered ${outcome}, not released`);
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

/** Reads the full fork commit sha from a pin file. */
export function readForkPin(pinPath: string): string {
  const commit = readFileSync(pinPath, "utf8").trim();
  if (!COMMIT_SHA_PATTERN.test(commit)) {
    throw new Error(`${pinPath} must hold one full 40-hex fork commit sha, got "${commit}"`);
  }
  return commit;
}

/** Creates the fork's worktree at the pinned commit and installs it, unless done before. Safe to run concurrently. */
export async function ensurePinnedCheckout(fork: PinnedFork): Promise<void> {
  if (isCheckoutInstalled(fork.checkoutPath)) return;
  await mkdir(dirname(fork.checkoutPath), { recursive: true });
  await withLock(`${fork.checkoutPath}.lock`, async () => {
    if (!existsSync(join(fork.checkoutPath, ".git"))) await addDetachedWorktree(fork);
    if (!isCheckoutInstalled(fork.checkoutPath)) await installCheckout(fork);
  });
}

let checkoutPreparation: Promise<void> | undefined;

/** Once per process: ensures the pinned checkout, or reports the `T3_CHECKOUT` override in use. */
function prepareCheckout(): Promise<void> {
  checkoutPreparation ??= process.env.T3_CHECKOUT === undefined
    ? ensurePinnedCheckout(PINNED_FORK)
    : reportCheckoutOverride(T3_CHECKOUT);
  return checkoutPreparation;
}

async function reportCheckoutOverride(checkoutPath: string): Promise<void> {
  const { stdout } = await execFileAsync("git", ["-C", checkoutPath, "rev-parse", "HEAD"]);
  console.info(`t3 rig: T3_CHECKOUT overrides t3-fork.pin: ${checkoutPath} at ${stdout.trim()}`);
}

function isCheckoutInstalled(checkoutPath: string): boolean {
  return existsSync(join(checkoutPath, "node_modules"));
}

async function addDetachedWorktree(fork: PinnedFork): Promise<void> {
  const hasCommit = await execFileAsync("git", ["-C", fork.repository, "cat-file", "-e", `${fork.commit}^{commit}`])
    .then(() => true, () => false);
  if (!hasCommit) {
    throw new Error(
      `t3-fork.pin pins ${fork.commit}, which ${fork.repository} lacks; fetch it: git -C ${fork.repository} fetch origin`,
    );
  }
  await execFileAsync("git", ["-C", fork.repository, "worktree", "add", "--detach", fork.checkoutPath, fork.commit]);
}

async function installCheckout(fork: PinnedFork): Promise<void> {
  const [command, ...args] = fork.installArgv;
  if (command === undefined) throw new Error("The fork's install command is empty");
  await execFileAsync(command, args, { cwd: fork.checkoutPath, maxBuffer: FORK_INSTALL_MAX_OUTPUT_BYTES })
    .catch((error: { stderr?: string }) => {
      throw new Error(
        `\`${fork.installArgv.join(" ")}\` failed in ${fork.checkoutPath}\n${error.stderr ?? String(error)}`,
      );
    });
}

/** Runs `work` while holding a lock dir; `mkdir` is atomic, so one process at a time gets it. */
async function withLock(lockPath: string, work: () => Promise<void>): Promise<void> {
  const deadline = Date.now() + LOCK_TIMEOUT_MS;
  while (!(await tryMakeDir(lockPath))) {
    if (Date.now() > deadline) {
      throw new Error(`Timed out waiting for the lock ${lockPath}; remove it if no test run holds it`);
    }
    await Bun.sleep(LOCK_POLL_INTERVAL_MS);
  }
  try {
    await work();
  } finally {
    await rm(lockPath, { recursive: true, force: true });
  }
}

async function tryMakeDir(path: string): Promise<boolean> {
  try {
    await mkdir(path);
    return true;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "EEXIST") return false;
    throw error;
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
