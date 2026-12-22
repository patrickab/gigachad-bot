// The adapter to agent-browser (contract session-browser): one headless Chrome per agent thread, driven by the
// `browser` tool (browser.ts) and streamed to the owner's Browser panel. The only code that runs agent-browser or
// knows its CLI, its sessions and its stream port.
// - A thread's agent-browser session is named from a hash of its id, so a restarted pi-host finds a running daemon
//   again; its persistent Chrome profile lives under `$GIGACHAD_TOOLS_STATE_DIR/browser/<session name>`
// - Every CLI call runs in its own systemd scope (as process.ts's tmux server): the daemon and Chrome it may start
//   outlive a restart of pi-host's service
// - The browser starts lazily on any command; agent-browser's idle shutdown or a crash only means the next command
//   starts it again, so the stream port is read anew on every `streamPort` call
// - Control bookkeeping lives in memory: a human (one stream socket) or the agent may run action commands; `run`
//   refuses an action command while a human holds control
import { createHash } from "node:crypto";
import { rm } from "node:fs/promises";
import { join } from "node:path";
import type { SessionId } from "harness-bridge";
import { childEnv } from "./childEnv";
import { toolsStateDir } from "./process";

export type BrowserControl = {
  /** Who may run action commands now. */
  holder: "agent" | "human";
  /** A `browser` tool call of this session runs an action command right now. */
  isAgentActing: boolean;
  /** When the agent's last action command finished, ISO 8601; null: none since pi-host started. */
  lastAgentActionAt: string | null;
};

export type BrowserSessions = {
  /** Starts the session's browser when none runs; its stream port, read anew on every call (a restarted daemon has a new one). */
  streamPort(session: SessionId): Promise<number>;
  /** Human `holderId` (one stream socket) holds control from now on; the last taker wins. */
  takeControl(session: SessionId, holderId: string): void;
  /** Gives control back to the agent; no-op unless `holderId` holds it. */
  releaseControl(session: SessionId, holderId: string): void;
  control(session: SessionId): BrowserControl;
  /** The id of the socket holding control, undefined while the agent holds it. */
  controlHolder(session: SessionId): string | undefined;
  /** Called on every change of a session's `BrowserControl`; returns the unsubscribe. */
  onControl(listener: (session: SessionId, control: BrowserControl) => void): () => void;
  /** Resizes the session's page viewport (CSS pixels), starting the browser when none runs. */
  setViewport(session: SessionId, width: number, height: number): Promise<void>;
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
};

export type BrowserSessionsOptions = {
  runner: BrowserCommandRunner;
  /** Parent of every thread's persistent Chrome profile. */
  profileRoot: string;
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
const BROWSER_SETTINGS = { AGENT_BROWSER_STREAM_QUALITY: "85", NO_COLOR: "1" };

type Viewport = { width: number; height: number };
type ControlState = { humanHolderId: string | undefined; actingCount: number; lastAgentActionAt: string | null };

/** Production instance, lazy: starts nothing until first used. */
export const browserSessions: AgentBrowser = createBrowserSessions({
  runner: scopedAgentBrowserRunner("agent-browser"),
  profileRoot: join(toolsStateDir, "browser"),
});

/** Runs `binary` in its own systemd user scope where available, with the child allowlist plus agent-browser's settings. */
export function scopedAgentBrowserRunner(binary: string): BrowserCommandRunner {
  return async (args, signal) => {
    const systemdRun = Bun.which("systemd-run");
    const argv = systemdRun ? [systemdRun, "--user", "--scope", "--quiet", "--collect", binary, ...args] : [binary, ...args];
    const child = Bun.spawn(argv, { env: { ...childEnv([]), ...BROWSER_SETTINGS }, stdout: "pipe", stderr: "pipe", signal });
    const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
    return { stdout, stderr, exitCode };
  };
}

export function createBrowserSessions(options: BrowserSessionsOptions): AgentBrowser {
  const controlStates = new Map<SessionId, ControlState>();
  /** The viewport last asked for per session; a launch applies it, so a start running meanwhile cannot undo it. */
  const requestedViewports = new Map<SessionId, Viewport>();
  const listeners = new Set<(session: SessionId, control: BrowserControl) => void>();
  let versionCheck: Promise<void> | undefined;

  const sessionName = (session: SessionId) =>
    `${SESSION_NAME_PREFIX}${createHash("sha256").update(session).digest("hex").slice(0, SESSION_HASH_LENGTH)}`;
  const profileDirectory = (session: SessionId) => join(options.profileRoot, sessionName(session));
  const sessionArgs = (session: SessionId) => ["--session", sessionName(session), "--profile", profileDirectory(session)];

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
    await ensureVersion();
    const data = await runJson(session, ["get", "url"], signal);
    const lifecycle = data.lifecycle as { launched?: boolean } | undefined;
    if (lifecycle?.launched) await applyViewport(session, signal);
  }

  async function applyViewport(session: SessionId, signal?: AbortSignal): Promise<void> {
    const { width, height } = requestedViewports.get(session) ?? DEFAULT_VIEWPORT;
    await runJson(session, ["set", "viewport", String(width), String(height)], signal);
  }

  async function streamPort(session: SessionId): Promise<number> {
    await ensureStarted(session);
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
    await ensureStarted(session);
    await applyViewport(session);
  }

  async function close(session: SessionId): Promise<void> {
    // No running daemon is fine: closing is idempotent, so its exit code is not checked
    await options.runner([...sessionArgs(session), "close"]);
    controlStates.delete(session);
    requestedViewports.delete(session);
    await rm(profileDirectory(session), { recursive: true, force: true });
  }

  return {
    streamPort,
    takeControl,
    releaseControl,
    control,
    controlHolder: (session) => controlStates.get(session)?.humanHolderId,
    onControl(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    setViewport,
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
