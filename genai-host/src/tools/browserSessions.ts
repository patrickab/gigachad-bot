// Runs one headless Chrome per agent thread through agent-browser. It starts with the first command, keeps its logins
// between starts, and is driven by the agent or, while they hold control, by the user.
import { createHash } from "node:crypto";
import { accessSync, constants, existsSync, readdirSync, readFileSync, readlinkSync } from "node:fs";
import { mkdir, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import type { SessionId } from "harness-bridge";
import { isMachineScarce } from "machine-settings";
import { errorMessage } from "../json";
import { browserEnvironment, inBrowserScope } from "./childEnv";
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

export type BrowserCommandOutput = { stdout: string; stderr: string; exitCode: number };

/** Runs agent-browser with `args` (everything after the binary name). */
export type BrowserCommandRunner = (args: string[], signal?: AbortSignal) => Promise<BrowserCommandOutput>;

export type AgentBrowser = {
  /**
   * Runs one agent-browser command (its CLI arguments, without session flags) on the session's browser, starting
   * it when none runs. An action command is refused while a human holds control and counts as the agent acting.
   */
  run(session: SessionId, args: string[], options: { isAction: boolean; signal?: AbortSignal }): Promise<BrowserCommandOutput>;
  /** Starts the session's browser when none runs. A restarted browser has another port. */
  streamPort(session: SessionId): Promise<number>;
  /** Starts nothing: undefined when no browser runs. */
  runningStreamPort(session: SessionId): Promise<number | undefined>;
  /** The human `holderId` holds control from now on; the last taker wins. */
  takeControl(session: SessionId, holderId: string): void;
  /** Gives control back to the agent; no-op unless `holderId` holds it. */
  releaseControl(session: SessionId, holderId: string): void;
  control(session: SessionId): BrowserControl;
  /** The human holding control, undefined while the agent holds it. */
  controlHolder(session: SessionId): string | undefined;
  /** Calls `listener` on every change of a session's control and when its browser started; returns the unsubscribe. */
  onControl(listener: (session: SessionId, control: BrowserControl) => void): () => void;
  /** Resizes the page (CSS pixels); without a running browser its next start applies it. */
  setViewport(session: SessionId, width: number, height: number): Promise<void>;
  /** Throws without a running browser. */
  readPage(session: SessionId): Promise<BrowserPageCopy>;
  viewerOpened(session: SessionId): void;
  viewerClosed(session: SessionId): void;
  /** Keeps `releaseIdle` from closing the session's browser until the returned function is called. */
  keepOpen(session: SessionId): () => void;
  /**
   * Closes every browser that went unused and unwatched for the idle window, keeping its profile, and tries again to
   * remove what is left of deleted threads. While the machine is scarce a shorter window counts, watched or not.
   * Answers the agent-browser names closed; rejects after trying all when one failed.
   */
  releaseIdle(): Promise<string[]>;
  /** Closes every running browser of this genai-host, watched or not, keeping the profiles. */
  releaseAll(): Promise<void>;
  /** Ends a deleted thread's browser and removes its profile. After a rejection `releaseIdle` tries again. */
  close(session: SessionId): Promise<void>;
};

export type BrowserSessionsOptions = {
  runner: BrowserCommandRunner;
  /** Parent of every thread's persistent Chrome profile. */
  profileRoot: string;
  /** How long a browser without a viewer may go unused. */
  idleReleaseMs?: number;
  /** How long any browser may go unused while the machine is scarce. */
  scarceReleaseMs?: number;
  /** Whether CPU or memory is scarce now; default never. */
  isScarce?: () => boolean;
  /** Clock in epoch milliseconds, for tests. */
  now?: () => number;
};

export class HumanHoldsControlError extends Error {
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
/** Suffix of the file beside a profile that says its thread was deleted; it goes last, so a restart finds what is left. */
const DELETED_SUFFIX = ".deleted";
const DEFAULT_VIEWPORT: Viewport = { width: 1440, height: 900 };
const DEFAULT_IDLE_RELEASE_MS = 10 * 60_000;
const DEFAULT_SCARCE_RELEASE_MS = 5 * 60_000;
const BROWSER_SETTINGS = { AGENT_BROWSER_STREAM_QUALITY: "85", NO_COLOR: "1" };
/** Agents need no animations, and one running animation keeps Chrome drawing. */
const CHROME_ARGS = ["--force-prefers-reduced-motion"];
/** Headless Chrome draws on the CPU unless told otherwise. */
const GPU_CHROME_ARGS = ["--use-angle=gl-egl", "--ignore-gpu-blocklist", "--enable-gpu-rasterization"];
const GPU_DEVICE_DIRECTORY = "/dev/dri";

const PAGE_COPY_SCRIPT = "({ url: location.href, session: { ...sessionStorage } })";

type Viewport = { width: number; height: number };
type ControlState = { humanHolderId: string | undefined; actingCount: number; lastAgentActionAt: string | null };

/** The running app's browsers. */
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

/** Runs `binary` so that a browser it starts outlives genai-host, within the CPU limits of browsers, where systemd scopes exist. */
export function scopedAgentBrowserRunner(binary: string): BrowserCommandRunner {
  return async (args, signal) => {
    const child = Bun.spawn(inBrowserScope([binary, ...args]), { env: { ...browserEnvironment(), ...BROWSER_SETTINGS, ...chromeSettings() }, stdout: "pipe", stderr: "pipe", signal });
    const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
    return { stdout, stderr, exitCode };
  };
}

export function createBrowserSessions(options: BrowserSessionsOptions): AgentBrowser {
  const controlStates = new Map<SessionId, ControlState>();
  const requestedViewports = new Map<SessionId, Viewport>();
  const listeners = new Set<(session: SessionId, control: BrowserControl) => void>();
  const lastUsedAtMs = new Map<SessionId, number>();
  /** By agent-browser name: the thread of a browser an earlier genai-host started is unknown. */
  const leftoverSeenAtMs = new Map<string, number>();
  const viewerCounts = new Map<SessionId, number>();
  /** Calls that need the browser to stay as it is, e.g. while the user decides. */
  const keepOpenCounts = new Map<SessionId, number>();
  const idleReleaseMs = options.idleReleaseMs ?? DEFAULT_IDLE_RELEASE_MS;
  const scarceReleaseMs = options.scarceReleaseMs ?? DEFAULT_SCARCE_RELEASE_MS;
  const isScarce = options.isScarce ?? (() => false);
  const now = options.now ?? Date.now;
  let versionCheck: Promise<void> | undefined;

  const sessionName = (session: SessionId) =>
    `${SESSION_NAME_PREFIX}${createHash("sha256").update(session).digest("hex").slice(0, SESSION_HASH_LENGTH)}`;
  const profileDirectory = (name: string) => join(options.profileRoot, name);
  const deletedMarker = (name: string) => join(options.profileRoot, `${name}${DELETED_SUFFIX}`);
  const namedSessionArgs = (name: string) => {
    const profile = profileDirectory(name);
    // agent-browser's own screenshot folder is shared and never emptied.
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

  async function runJson(session: SessionId, args: string[], signal?: AbortSignal): Promise<JsonResponseData> {
    const output = await options.runner([...sessionArgs(session), "--json", ...args], signal);
    return parseJsonResponse(output, args);
  }

  async function ensureStarted(session: SessionId, signal?: AbortSignal): Promise<void> {
    await ensureVersion();
    lastUsedAtMs.set(session, now());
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

  function keepOpen(session: SessionId): () => void {
    keepOpenCounts.set(session, (keepOpenCounts.get(session) ?? 0) + 1);
    return () => {
      const remaining = (keepOpenCounts.get(session) ?? 0) - 1;
      if (remaining > 0) keepOpenCounts.set(session, remaining);
      else keepOpenCounts.delete(session);
      if (lastUsedAtMs.has(session)) lastUsedAtMs.set(session, now());
    };
  }

  function isIdle(session: SessionId, usedAtMs: number, isMachineShort: boolean): boolean {
    const { holder, isAgentActing } = control(session);
    if (isAgentActing || holder === "human" || keepOpenCounts.has(session)) return false;
    const unusedMs = now() - usedAtMs;
    if (isMachineShort && unusedMs >= scarceReleaseMs) return true;
    return !viewerCounts.has(session) && unusedMs >= idleReleaseMs;
  }

  /** Resolves when the browser is gone or none ran, rejects while it still runs. */
  async function closeBrowser(name: string): Promise<void> {
    const output = await options.runner([...namedSessionArgs(name), "close"]);
    if (output.exitCode !== 0) {
      const detail = (output.stderr || output.stdout).trim();
      throw new Error(`browser ${name} did not close (exit ${output.exitCode}): ${detail || "no output"}`);
    }
    // agent-browser reports success for a Chrome that outlived its killed daemon.
    const chromePid = runningChromePid(profileDirectory(name));
    if (chromePid === undefined) return;
    process.kill(chromePid, "SIGTERM");
    throw new Error(`browser ${name} still ran without agent-browser, Chrome ${chromePid} was told to end`);
  }

  async function release(session: SessionId): Promise<void> {
    const usedAtMs = lastUsedAtMs.get(session);
    lastUsedAtMs.delete(session);
    try {
      await closeBrowser(sessionName(session));
    } catch (error) {
      const isUsedAgain = lastUsedAtMs.has(session);
      if (usedAtMs !== undefined && !isUsedAgain) lastUsedAtMs.set(session, usedAtMs);
      throw error;
    }
  }

  function deletedNames(): string[] {
    if (!existsSync(options.profileRoot)) return [];
    const markers = readdirSync(options.profileRoot).filter((entry) => entry.endsWith(DELETED_SUFFIX));
    return markers.map((marker) => marker.slice(0, -DELETED_SUFFIX.length));
  }

  async function removeDeleted(name: string): Promise<void> {
    await closeBrowser(name);
    await rm(profileDirectory(name), { recursive: true, force: true });
    await rm(deletedMarker(name), { force: true });
  }

  /** Bring `leftoverSeenAtMs` up to date with the browsers running now. */
  async function trackLeftovers(): Promise<void> {
    if (!existsSync(options.profileRoot)) return;
    const names = await runningNames();
    const usedNames = new Set([...lastUsedAtMs.keys()].map(sessionName));
    // Development and production share agent-browser's session list: only a profile here marks a browser as ours.
    const isLeftover = (name: string) =>
      name.startsWith(SESSION_NAME_PREFIX) && !usedNames.has(name) && existsSync(profileDirectory(name));
    const leftovers = new Set(names.filter(isLeftover));
    for (const name of leftoverSeenAtMs.keys()) if (!leftovers.has(name)) leftoverSeenAtMs.delete(name);
    for (const name of leftovers) if (!leftoverSeenAtMs.has(name)) leftoverSeenAtMs.set(name, now());
  }

  async function releaseIdle(): Promise<string[]> {
    await trackLeftovers();
    const isMachineShort = isScarce();
    const leftoverReleaseMs = isMachineShort ? Math.min(scarceReleaseMs, idleReleaseMs) : idleReleaseMs;
    const idleSessions = [...lastUsedAtMs].filter(([session, usedAtMs]) => isIdle(session, usedAtMs, isMachineShort)).map(([session]) => session);
    const deleted = deletedNames();
    const idleLeftovers = [...leftoverSeenAtMs]
      .filter(([name, seenAtMs]) => !deleted.includes(name) && now() - seenAtMs >= leftoverReleaseMs)
      .map(([name]) => name);
    await allFinished([...idleSessions.map(release), ...idleLeftovers.map(closeBrowser), ...deleted.map(removeDeleted)]);
    return [...idleSessions.map(sessionName), ...idleLeftovers, ...deleted];
  }

  async function releaseAll(): Promise<void> {
    await trackLeftovers();
    await allFinished([...[...lastUsedAtMs.keys()].map(release), ...[...leftoverSeenAtMs.keys()].map(closeBrowser)]);
  }

  async function close(session: SessionId): Promise<void> {
    const name = sessionName(session);
    const hadBrowser = lastUsedAtMs.has(session) || existsSync(profileDirectory(name));
    lastUsedAtMs.delete(session);
    controlStates.delete(session);
    requestedViewports.delete(session);
    if (!hadBrowser) return;
    await mkdir(options.profileRoot, { recursive: true });
    await writeFile(deletedMarker(name), "");
    await removeDeleted(name);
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
    keepOpen,
    releaseIdle,
    releaseAll,
    close,
    run,
  };
}

/** Waits for all of `actions`, then rejects with every failure's message when any failed. */
async function allFinished(actions: Promise<void>[]): Promise<void> {
  const results = await Promise.allSettled(actions);
  const failures = results.filter((result) => result.status === "rejected");
  if (failures.length > 0) throw new Error(failures.map(({ reason }) => errorMessage(reason)).join("; "));
}

/** The process of the Chrome that runs on `profile`, undefined when none does. */
function runningChromePid(profile: string): number | undefined {
  try {
    // Chrome's lock is a link to `<host>-<pid>` and stays behind when Chrome is killed.
    const pid = Number(readlinkSync(join(profile, "SingletonLock")).split("-").at(-1));
    const isOnProfile = readFileSync(`/proc/${pid}/cmdline`, "utf8").includes(`--user-data-dir=${profile}`);
    return isOnProfile ? pid : undefined;
  } catch (error) {
    const isGone = ["ENOENT", "ESRCH"].includes((error as NodeJS.ErrnoException).code ?? "");
    if (isGone) return undefined;
    throw error;
  }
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
    throw new Error(`agent-browser could not be run: ${errorMessage(error)}`);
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
