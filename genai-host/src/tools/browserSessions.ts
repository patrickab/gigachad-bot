// The adapter to agent-browser (contract session-browser): one headless Chrome per agent thread, driven by the
// `browser` tool (browser.ts) and streamed to the owner's Browser panel. The only code that runs agent-browser or
// knows its CLI, its sessions and its stream port.
// - A thread's agent-browser session is named from a hash of its id, so a restarted genai-host finds a running daemon
//   again; its persistent Chrome profile lives under `$GIGACHAD_TOOLS_STATE_DIR/browser/<session name>`
// - Screenshots without a path of their own land inside that profile, so `close` removes them; agent-browser's default
//   folder is shared and never emptied
// - Every CLI call runs in its own systemd scope (as process.ts's tmux server): the daemon and Chrome it may start
//   outlive a restart of genai-host's service. The scope is limited to 2 cores and lies in the slice that limits all
//   browsers together. Where no scope can be had (a preview), `releaseAll` ends them at shutdown
// - The browser starts lazily on any command and on `streamPort` (the user opened it), never on `runningStreamPort` or
//   `setViewport`, which an open panel calls by itself; a release, agent-browser's idle shutdown or a crash only means the next
//   command starts it again, so the stream port is read anew on every `streamPort` call
// - Idle release: `releaseIdle` closes every browser nobody used for `idleReleaseMs` while no Browser panel watched it,
//   keeping its profile (logins survive). While the machine is scarce of CPU or memory, `scarceReleaseMs` is enough and
//   a watching panel does not keep it; the agent acting or a human in control always does. A rendering headless Chrome costs whole cores, and agent-browser's own idle
//   timer is not enough: one ran on for hours
// - Browsers an earlier genai-host left running count as used when first seen. A profile under `profileRoot` marks them as
//   ours: development and production share agent-browser's session list
// - Control bookkeeping lives in memory: a human (one stream socket) or the agent may run action commands; `run`
//   refuses an action command while a human holds control
import { createHash } from "node:crypto";
import { accessSync, constants, existsSync, readdirSync } from "node:fs";
import { rm } from "node:fs/promises";
import { join } from "node:path";
import type { SessionId } from "harness-bridge";
import { isMachineScarce } from "../machineScarcity";
import { childEnv, inBrowserScope } from "./childEnv";
import { toolsStateDir } from "./process";

export type BrowserControl = {
  /** Who may run action commands now. */
  holder: "agent" | "human";
  /** A `browser` tool call of this session runs an action command right now. */
  isAgentActing: boolean;
  /** When the agent's last action command finished, ISO 8601; null: none since genai-host started. */
  lastAgentActionAt: string | null;
};

/** What another browser needs to open the same page in the same state. */
export type BrowserPageCopy = { url: string; session: Record<string, string> };

export type BrowserSessions = {
  /** Starts the session's browser when none runs; its stream port, read anew on every call (a restarted daemon has a new one). */
  streamPort(session: SessionId): Promise<number>;
  /** The stream port of the session's browser if one runs; starts nothing. */
  runningStreamPort(session: SessionId): Promise<number | undefined>;
  /** Human `holderId` (one stream socket) holds control from now on; the last taker wins. */
  takeControl(session: SessionId, holderId: string): void;
  /** Gives control back to the agent; no-op unless `holderId` holds it. */
  releaseControl(session: SessionId, holderId: string): void;
  control(session: SessionId): BrowserControl;
  /** The id of the socket holding control, undefined while the agent holds it. */
  controlHolder(session: SessionId): string | undefined;
  /** Called on every change of a session's `BrowserControl` and when its browser started; returns the unsubscribe. */
  onControl(listener: (session: SessionId, control: BrowserControl) => void): () => void;
  /** Resizes the session's page viewport (CSS pixels); without a running browser its next start applies it. */
  setViewport(session: SessionId, width: number, height: number): Promise<void>;
  /** The address and `sessionStorage` of the page the session's browser shows; throws without a running browser. */
  readPage(session: SessionId): Promise<BrowserPageCopy>;
  /** A Browser panel started or stopped watching the session: a watched browser is released only while the machine is scarce. */
  viewerOpened(session: SessionId): void;
  viewerClosed(session: SessionId): void;
  /** The thread ended: close its browser, keep its profile; the next command starts it again. Idempotent. */
  release(session: SessionId): Promise<void>;
  /** Release every idle browser (file comment, "Idle release"); answers the agent-browser names released. */
  releaseIdle(): Promise<string[]>;
  /** The thread was deleted: close its browser, drop its state and its profile directory; idempotent. */
  close(session: SessionId): Promise<void>;
};

export type BrowserCommandOutput = { stdout: string; stderr: string; exitCode: number };

/** Runs agent-browser with `args` (everything after the binary name). */
export type BrowserCommandRunner = (args: string[], signal?: AbortSignal) => Promise<BrowserCommandOutput>;

/** What the `browser` tool needs beyond the contract's seam. */
export type AgentBrowser = BrowserSessions & {
  /**
   * Runs one agent-browser command (its CLI arguments, without session flags) on the session's browser, starting
   * it when none runs. An action command is refused while a human holds control and counts as the agent acting.
   */
  run(session: SessionId, args: string[], options: { isAction: boolean; signal?: AbortSignal }): Promise<BrowserCommandOutput>;
  /** Close every running browser of this genai-host, watched or not, keeping the profiles. */
  releaseAll(): Promise<void>;
};

export type BrowserSessionsOptions = {
  runner: BrowserCommandRunner;
  /** Parent of every thread's persistent Chrome profile. */
  profileRoot: string;
  /** How long a browser without a viewer may go unused before `releaseIdle` closes it. */
  idleReleaseMs?: number;
  /** How long any browser may go unused while the machine is scarce. */
  scarceReleaseMs?: number;
  /** Whether CPU or memory is scarce now; default never. */
  isScarce?: () => boolean;
  /** Clock in epoch milliseconds, for tests. */
  now?: () => number;
};

class HumanHoldsControlError extends Error {
  constructor() {
    super(
      "The user holds control of this browser right now, so action commands are refused. " +
        "Read-only commands (snapshot, get, screenshot, ...) still work. Wait, or ask the user to hand control back.",
    );
  }
}

const MINIMUM_VERSION = [0, 45, 0] as const;
const SESSION_NAME_PREFIX = "gc-";
const SESSION_HASH_LENGTH = 16;
const DEFAULT_VIEWPORT: Viewport = { width: 1440, height: 900 };
const DEFAULT_IDLE_RELEASE_MS = 10 * 60_000;
const DEFAULT_SCARCE_RELEASE_MS = 5 * 60_000;
const BROWSER_SETTINGS = { AGENT_BROWSER_STREAM_QUALITY: "85", NO_COLOR: "1" };
/** Agents need no animations: one running tool's row keeps Chrome drawing at 13-22% of a core, without a GPU at 39-56%; a still page costs about 1%. */
const CHROME_ARGS = ["--force-prefers-reduced-motion"];
/** Headless Chrome draws on the CPU unless told otherwise: an animated page then costs several cores and streams at a third of the frames. */
const GPU_CHROME_ARGS = ["--use-angle=gl-egl", "--ignore-gpu-blocklist", "--enable-gpu-rasterization"];
const GPU_DEVICE_DIRECTORY = "/dev/dri";

const PAGE_COPY_SCRIPT = "({ url: location.href, session: { ...sessionStorage } })";

type Viewport = { width: number; height: number };
type ControlState = { humanHolderId: string | undefined; actingCount: number; lastAgentActionAt: string | null };

/** Production instance, lazy: starts nothing until first used. */
export const browserSessions: AgentBrowser = createBrowserSessions({
  runner: scopedAgentBrowserRunner("agent-browser"),
  profileRoot: join(toolsStateDir, "browser"),
  isScarce: isMachineScarce,
});

/** agent-browser's Chrome arguments: reduced motion always, GPU drawing where this user can open a render device. */
export function chromeSettings(deviceDirectory = GPU_DEVICE_DIRECTORY): Record<string, string> {
  const canOpen = (device: string) => {
    try {
      accessSync(join(deviceDirectory, device), constants.R_OK | constants.W_OK);
      return true;
    } catch {
      return false;
    }
  };
  const devices = existsSync(deviceDirectory) ? readdirSync(deviceDirectory) : [];
  const hasGpu = devices.some((device) => device.startsWith("renderD") && canOpen(device));
  return { AGENT_BROWSER_ARGS: [...CHROME_ARGS, ...(hasGpu ? GPU_CHROME_ARGS : [])].join(",") };
}

/** Runs `binary` in its own scope of the browser slice where available, with the child allowlist plus agent-browser's settings. */
export function scopedAgentBrowserRunner(binary: string): BrowserCommandRunner {
  return async (args, signal) => {
    const child = Bun.spawn(inBrowserScope([binary, ...args]), { env: { ...childEnv([]), ...BROWSER_SETTINGS, ...chromeSettings() }, stdout: "pipe", stderr: "pipe", signal });
    const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
    return { stdout, stderr, exitCode };
  };
}

export function createBrowserSessions(options: BrowserSessionsOptions): AgentBrowser {
  const controlStates = new Map<SessionId, ControlState>();
  /** The viewport last asked for per session; a launch applies it, so a start running meanwhile cannot undo it. */
  const requestedViewports = new Map<SessionId, Viewport>();
  const listeners = new Set<(session: SessionId, control: BrowserControl) => void>();
  /** When each browser this process started was last used; a session is absent once released or closed. */
  const lastUsedAtMs = new Map<SessionId, number>();
  /** When each running browser of an earlier genai-host was first seen, by agent-browser name: its thread is unknown. */
  const leftoverSeenAtMs = new Map<string, number>();
  const viewerCounts = new Map<SessionId, number>();
  const idleReleaseMs = options.idleReleaseMs ?? DEFAULT_IDLE_RELEASE_MS;
  const scarceReleaseMs = options.scarceReleaseMs ?? DEFAULT_SCARCE_RELEASE_MS;
  const isScarce = options.isScarce ?? (() => false);
  const now = options.now ?? Date.now;
  let versionCheck: Promise<void> | undefined;

  const sessionName = (session: SessionId) =>
    `${SESSION_NAME_PREFIX}${createHash("sha256").update(session).digest("hex").slice(0, SESSION_HASH_LENGTH)}`;
  const profileDirectory = (session: SessionId) => join(options.profileRoot, sessionName(session));
  const namedSessionArgs = (name: string) => {
    const profile = join(options.profileRoot, name);
    return ["--session", name, "--profile", profile, "--screenshot-dir", join(profile, "screenshots")];
  };
  const sessionArgs = (session: SessionId) => namedSessionArgs(sessionName(session));

  function controlState(session: SessionId): ControlState {
    let state = controlStates.get(session);
    if (state === undefined) {
      state = { humanHolderId: undefined, actingCount: 0, lastAgentActionAt: null };
      controlStates.set(session, state);
    }
    return state;
  }

  function control(session: SessionId): BrowserControl {
    const state = controlStates.get(session);
    return {
      holder: state?.humanHolderId === undefined ? "agent" : "human",
      isAgentActing: (state?.actingCount ?? 0) > 0,
      lastAgentActionAt: state?.lastAgentActionAt ?? null,
    };
  }

  function notify(session: SessionId): void {
    const current = control(session);
    for (const listener of listeners) listener(session, current);
  }

  function ensureVersion(): Promise<void> {
    versionCheck ??= checkVersion(options.runner).catch((error: unknown) => {
      versionCheck = undefined; // an upgraded agent-browser is picked up by the next use
      throw error;
    });
    return versionCheck;
  }

  /** Runs `args` on the session's browser as JSON; throws with agent-browser's error when it fails. */
  async function runJson(session: SessionId, args: string[], signal?: AbortSignal): Promise<JsonResponseData> {
    const output = await options.runner([...sessionArgs(session), "--json", ...args], signal);
    return parseJsonResponse(output, args);
  }

  /** Starts the browser when none runs; a freshly launched one gets the session's viewport. */
  async function ensureStarted(session: SessionId, signal?: AbortSignal): Promise<void> {
    lastUsedAtMs.set(session, now());
    await ensureVersion();
    const data = await runJson(session, ["get", "url"], signal);
    const lifecycle = data.lifecycle as { launched?: boolean } | undefined;
    if (!lifecycle?.launched) return;
    await applyViewport(session, signal);
    notify(session);
  }

  async function applyViewport(session: SessionId, signal?: AbortSignal): Promise<void> {
    const { width, height } = requestedViewports.get(session) ?? DEFAULT_VIEWPORT;
    await runJson(session, ["set", "viewport", String(width), String(height)], signal);
  }

  async function runningNames(): Promise<string[]> {
    const args = ["--json", "session", "list"];
    return (parseJsonResponse(await options.runner(args), args) as { sessions: string[] }).sessions;
  }

  const isRunning = async (session: SessionId) => (await runningNames()).includes(sessionName(session));

  async function streamPort(session: SessionId): Promise<number> {
    await ensureStarted(session);
    return readStreamPort(session);
  }

  async function runningStreamPort(session: SessionId): Promise<number | undefined> {
    if (!(await isRunning(session))) return undefined;
    // One an earlier genai-host started is this session's from now on.
    if (!lastUsedAtMs.has(session)) lastUsedAtMs.set(session, now());
    return readStreamPort(session);
  }

  async function readStreamPort(session: SessionId): Promise<number> {
    const status = await runJson(session, ["stream", "status"]);
    if (typeof status.port === "number") return status.port;
    const enabled = await runJson(session, ["stream", "enable"]);
    if (typeof enabled.port === "number") return enabled.port;
    throw new Error(`agent-browser reported no stream port for ${sessionName(session)}`);
  }

  async function run(session: SessionId, args: string[], runOptions: { isAction: boolean; signal?: AbortSignal }): Promise<BrowserCommandOutput> {
    if (runOptions.isAction && control(session).holder === "human") throw new HumanHoldsControlError();
    await ensureStarted(session, runOptions.signal);
    if (!runOptions.isAction) return options.runner([...sessionArgs(session), ...args], runOptions.signal);

    const state = controlState(session);
    state.actingCount += 1;
    notify(session);
    try {
      return await options.runner([...sessionArgs(session), ...args], runOptions.signal);
    } finally {
      state.actingCount -= 1;
      lastUsedAtMs.set(session, now());
      state.lastAgentActionAt = new Date().toISOString();
      notify(session);
    }
  }

  function takeControl(session: SessionId, holderId: string): void {
    controlState(session).humanHolderId = holderId;
    notify(session);
  }

  function releaseControl(session: SessionId, holderId: string): void {
    const state = controlStates.get(session);
    if (state?.humanHolderId !== holderId) return;
    state.humanHolderId = undefined;
    notify(session);
  }

  async function setViewport(session: SessionId, width: number, height: number): Promise<void> {
    requestedViewports.set(session, { width, height });
    if (await isRunning(session)) await applyViewport(session);
  }

  async function readPage(session: SessionId): Promise<BrowserPageCopy> {
    if (!(await isRunning(session))) throw new Error("no browser runs");
    return (await runJson(session, ["eval", PAGE_COPY_SCRIPT])).result as BrowserPageCopy;
  }

  function viewerOpened(session: SessionId): void {
    viewerCounts.set(session, (viewerCounts.get(session) ?? 0) + 1);
  }

  function viewerClosed(session: SessionId): void {
    const remaining = (viewerCounts.get(session) ?? 0) - 1;
    if (remaining > 0) viewerCounts.set(session, remaining);
    else viewerCounts.delete(session);
    // The idle window starts when the last viewer leaves, not at the last command before it.
    if (lastUsedAtMs.has(session)) lastUsedAtMs.set(session, now());
  }

  function isIdle(session: SessionId, usedAtMs: number, isMachineShort: boolean): boolean {
    const { holder, isAgentActing } = control(session);
    if (isAgentActing || holder === "human") return false;
    const unusedMs = now() - usedAtMs;
    if (isMachineShort && unusedMs >= scarceReleaseMs) return true;
    return !viewerCounts.has(session) && unusedMs >= idleReleaseMs;
  }

  /** No running daemon is fine: closing is idempotent, so its exit code is not checked. */
  async function closeBrowser(name: string): Promise<void> {
    await options.runner([...namedSessionArgs(name), "close"]);
  }

  async function release(session: SessionId): Promise<void> {
    lastUsedAtMs.delete(session);
    await closeBrowser(sessionName(session));
  }

  /** Bring `leftoverSeenAtMs` up to date with the browsers running now. */
  async function trackLeftovers(): Promise<void> {
    if (!existsSync(options.profileRoot)) return;
    const names = await runningNames();
    const usedNames = new Set([...lastUsedAtMs.keys()].map(sessionName));
    const isLeftover = (name: string) =>
      name.startsWith(SESSION_NAME_PREFIX) && !usedNames.has(name) && existsSync(join(options.profileRoot, name));
    const leftovers = new Set(names.filter(isLeftover));
    for (const name of leftoverSeenAtMs.keys()) if (!leftovers.has(name)) leftoverSeenAtMs.delete(name);
    for (const name of leftovers) if (!leftoverSeenAtMs.has(name)) leftoverSeenAtMs.set(name, now());
  }

  async function releaseIdle(): Promise<string[]> {
    await trackLeftovers();
    const isMachineShort = isScarce();
    const leftoverReleaseMs = isMachineShort ? Math.min(scarceReleaseMs, idleReleaseMs) : idleReleaseMs;
    const idleSessions = [...lastUsedAtMs].filter(([session, usedAtMs]) => isIdle(session, usedAtMs, isMachineShort)).map(([session]) => session);
    const idleLeftovers = [...leftoverSeenAtMs].filter(([, seenAtMs]) => now() - seenAtMs >= leftoverReleaseMs).map(([name]) => name);
    await Promise.all([...idleSessions.map(release), ...idleLeftovers.map(closeBrowser)]);
    return [...idleSessions.map(sessionName), ...idleLeftovers];
  }

  async function releaseAll(): Promise<void> {
    await trackLeftovers();
    await Promise.all([...[...lastUsedAtMs.keys()].map(release), ...[...leftoverSeenAtMs.keys()].map(closeBrowser)]);
  }

  async function close(session: SessionId): Promise<void> {
    await release(session);
    controlStates.delete(session);
    requestedViewports.delete(session);
    await rm(profileDirectory(session), { recursive: true, force: true });
  }

  return {
    streamPort,
    runningStreamPort,
    takeControl,
    releaseControl,
    control,
    controlHolder: (session) => controlStates.get(session)?.humanHolderId,
    onControl(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    setViewport,
    readPage,
    viewerOpened,
    viewerClosed,
    release,
    releaseIdle,
    releaseAll,
    close,
    run,
  };
}

type JsonResponseData = { [key: string]: unknown };

/** The `data` of agent-browser's `--json` answer; throws with its `error` when it failed. */
export function parseJsonResponse(output: BrowserCommandOutput, args: string[]): JsonResponseData {
  let response: { success?: boolean; data?: JsonResponseData | null; error?: string | null };
  try {
    response = JSON.parse(output.stdout);
  } catch {
    const detail = (output.stderr || output.stdout).trim();
    throw new Error(`agent-browser ${args.join(" ")} failed (exit ${output.exitCode}): ${detail || "no output"}`);
  }
  if (!response.success) throw new Error(response.error ?? `agent-browser ${args.join(" ")} failed (exit ${output.exitCode})`);
  return response.data ?? {};
}

async function checkVersion(runner: BrowserCommandRunner): Promise<void> {
  const output = await runner(["--version"]).catch((error: unknown) => {
    throw new Error(`agent-browser could not be run: ${error instanceof Error ? error.message : String(error)}`);
  });
  const found = /(\d+)\.(\d+)\.(\d+)/.exec(output.stdout);
  const minimum = MINIMUM_VERSION.join(".");
  if (output.exitCode !== 0 || found === null) {
    throw new Error(`agent-browser ${minimum} or newer is needed; \`agent-browser --version\` printed: ${(output.stdout + output.stderr).trim() || "nothing"}`);
  }
  const version = found.slice(1).map(Number);
  if (!isAtLeast(version, MINIMUM_VERSION)) throw new Error(`agent-browser ${minimum} or newer is needed, found ${found[0]}`);
}

function isAtLeast(version: number[], minimum: readonly number[]): boolean {
  for (let index = 0; index < minimum.length; index += 1) {
    if (version[index] !== minimum[index]) return version[index] > minimum[index];
  }
  return true;
}
