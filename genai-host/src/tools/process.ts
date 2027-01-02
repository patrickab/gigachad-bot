// The `terminal` tool: long-running and interactive processes in tmux windows the user can attach to. The session that
// started one is told when it exits or prints a line matching `notify`; where systemd user scopes exist, processes
// outlive genai-host. Run with RUNNER_FLAG, this file is the program inside such a window.
import { execFile, spawn, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { closeSync, createReadStream, createWriteStream, openSync } from "node:fs";
import { appendFile, chmod, mkdir, open, readdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import { connect, createServer } from "node:net";
import { constants as osConstants, tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { StringDecoder } from "node:string_decoder";
import { promisify } from "node:util";
import { EngineError, type InjectedContext, type Json, type SessionId } from "harness-bridge";
import type { Tool, ToolContext } from "harness-bridge/tools";
import type { Answer } from "../answer-schemas";
import { stateDir } from "../auth";
import { errorMessage, readIfPresent, writeAtomically } from "../json";
import { canUseUserScope, commandEnvironment, inUserScope } from "./childEnv";
import type { ToolDeps, ToolFactory } from "./deps";

export type ProcessToolsOptions = {
  stateDirectory: string;
  tmuxSocketPath: string;
  pollIntervalMs: number;
  /** Start a new tmux server in its own systemd scope, so restarting genai-host's service does not kill it. */
  isolateFromService: boolean;
  /** How long the processes of a deleted session have to end after the hangup, before SIGKILL. Default: 3 s. */
  hangupGraceMs?: number;
  /** A report is not dropped for its refusals before this long after the first one. Default: 0. */
  minRefusalSpanMs?: number;
};

export type ProcessTools = {
  tools: Tool[];
  /** Looks for exits and `notify` matches now, or joins the look under way; resolves once the found ones were reported or postponed. */
  poll(): Promise<void>;
  /** Ends every process of a deleted session and reports nothing more for it; rejects when a process survives. */
  endSession(session: SessionId): Promise<void>;
  /** Stops the watcher; processes keep running. */
  close(): void;
};

export const toolsStateDir = process.env.GIGACHAD_TOOLS_STATE_DIR || stateDir;

/** The longest path of a Unix socket on Linux: 108 bytes with the closing zero. */
const MAX_SOCKET_PATH_BYTES = 107;

/** tmux's socket in `directory`, else, as in a review preview's long state folder, in a short folder of its own. */
export function tmuxSocketPathIn(directory: string): string {
  const path = join(directory, "tmux.sock");
  if (Buffer.byteLength(path) <= MAX_SOCKET_PATH_BYTES) return path;
  const folderName = createHash("sha256").update(directory).digest("hex").slice(0, 16);
  return join(tmpdir(), `gigachad-terminal-${folderName}`, "tmux.sock");
}

const DEFAULT_OPTIONS: ProcessToolsOptions = {
  stateDirectory: `${toolsStateDir}/terminal`,
  tmuxSocketPath: tmuxSocketPathIn(`${toolsStateDir}/terminal`),
  pollIntervalMs: 2_000,
  isolateFromService: true,
  // Outlasts a Pi that cannot start for a while, as when the machine is short of memory
  minRefusalSpanMs: 5 * 60_000,
};

const TOOL_NAME = "terminal";
const STATUS_KEY = "agent-proc";
const RUNNER_FLAG = "--gigachad-terminal-runner";
const WINDOW_PREFIX = "agent-";
const SESSION_FOLDER_PREFIX = "gc-";
const NAME_PATTERN = /^[A-Za-z0-9_.-]{1,64}$/;
const VARIABLE_PATTERN = /^[A-Z_][A-Z0-9_]*$/;
const OPERATIONS_REFUSED_WHILE_READING: ReadonlySet<string> = new Set(["start", "send", "keys"]);
const DEFAULT_LOG_LINES = 40;
const MAX_RESULT_CHARS = 6_000;
const TAIL_LINES = 20;
const MAX_WAKE_CHARS = 500;
const STOP_GRACE_MS = 3_000;
const STOP_CHECK_MS = 100;
const MAX_RETRY_DELAY_MS = 60_000;
/** A report refused this often as `unavailable` by an engine that answers can be dropped: each try may start a failing turn. */
const MAX_UNAVAILABLE_REFUSALS = 5;
const KILL_TIMEOUT_MS = 2_000;
const LOST_GRACE_MS = 5_000;
const SECRET_HANDOFF_TIMEOUT_MS = 10_000;
const PIPE_FLUSH_MS = 300;
const OUTPUT_DRAIN_TIMEOUT_MS = 2_000;
// The first output in the FIFO: it shows that the shell behind `pipe-pane` holds the write end
const SHELL_CONNECTED_MARK = "\n";

/** What tmux prints when no server runs on the socket, or it exits while asked: every window in it is gone. */
const NO_SERVER_ANSWER = /^(no server running on |error connecting to .* \(No such file or directory\)|server exited)/m;

const execFileAsync = promisify(execFile);

export const processTools: ToolFactory = (deps) => registerProcessTools(deps, DEFAULT_OPTIONS);

/** The `terminal` tool over `options`; its processes end with their session and, without a user scope to outlive it, with genai-host. */
export function registerProcessTools(deps: ToolDeps, options: ProcessToolsOptions, hasUserScope = canUseUserScope()): Tool[] {
  const started = Promise.withResolvers<void>();
  deps.lifecycle.onStarted(async () => started.resolve());
  const { tools, endSession, close } = createProcessTools(deps, options, started.promise);
  deps.lifecycle.onSessionDeleted(endSession);
  deps.lifecycle.onClose(async () => {
    close();
    if (!hasUserScope) await endTerminals(options.tmuxSocketPath);
  });
  return tools;
}

/** Ends the tmux server at `tmuxSocketPath`, if one runs, with every process in it. */
export async function endTerminals(tmuxSocketPath = DEFAULT_OPTIONS.tmuxSocketPath): Promise<void> {
  await execFileAsync("tmux", ["-S", tmuxSocketPath, "kill-server"], { env: commandEnvironment() }).catch(() => undefined);
}

/** What `tmux -S <socketPath> attach -t <session>` needs. */
export type RunningTerminal = Answer<"RunningTerminal">;

function tmuxSessionOf(session: SessionId): string {
  return `${SESSION_FOLDER_PREFIX}${createHash("sha256").update(session).digest("hex").slice(0, 12)}`;
}

/** Where the running processes of `session` can be attached to, null when none runs. */
export async function runningTerminal(session: SessionId, socketPath = DEFAULT_OPTIONS.tmuxSocketPath): Promise<RunningTerminal | null> {
  const tmuxSession = tmuxSessionOf(session);
  const listWindows = ["-S", socketPath, "list-windows", "-t", `=${tmuxSession}`, "-F", "#{window_name}"];
  // tmux fails when the server or the session is gone: both end with their last window
  const windowNames = await execFileAsync("tmux", listWindows, { env: commandEnvironment() }).then(({ stdout }) => stdout.split("\n"), () => []);
  const isProcessRunning = windowNames.some((name) => name.startsWith(WINDOW_PREFIX));
  return isProcessRunning ? { socketPath, session: tmuxSession } : null;
}

type RunRecord = {
  session: SessionId;
  role: string;
  name: string;
  command: string;
  cwd: string;
  notify: string | null;
  startedAt: number;
};

type RunPaths = {
  record: string;
  /** Output with every secret masked. */
  log: string;
  /** The exit code, `stopped` or `lost`; there once the run ended. */
  exit: string;
  /** Empty; there once no exit report is owed to the agent. */
  reported: string;
  /** How many bytes of the log were looked through for `notify`. */
  notifyOffset: string;
  socket: string;
  fifo: string;
};

type RunState = { isRunning: true } | { isRunning: false; exit: string };

type EndedRun = { record: RunRecord; exit: string };

type Retry = { delayMs: number; dueAt: number; refusalCount: number; firstRefusedAt: number | null };

/** What tmux listed, and the runs whose window was open before it was asked: only those can be found lost by it. */
type WindowListing = { windowIds: Map<string, string>; openedRuns: Map<string, RunRecord> };

type Replacement = { value: string; marker: string };

const INPUT_SCHEMA = {
  type: "object",
  properties: {
    op: { type: "string", enum: ["start", "logs", "send", "keys", "stop", "list"] },
    name: { type: "string", description: "Process name (letters, digits, . _ -); window agent-<name>" },
    command: { type: "string", description: "start: shell command, run with bash -o pipefail" },
    cwd: { type: "string", description: "start: working directory; required for a session without a workspace, relative to the workspace otherwise" },
    notify: { type: "string", description: "start: regular expression (case-insensitive); a matching output line also wakes you (e.g. servers: 'listening|error')" },
    secrets: {
      type: "object",
      additionalProperties: { type: "string" },
      description: "start: {ENV_VAR: allow-listed secret name or request handle}; set as environment variables of this process only, masked in its output",
    },
    text: { type: "string", description: "send: text typed followed by Enter. keys: space-separated tmux keys, e.g. 'C-c' or 'Up Enter'" },
    lines: { type: "number", description: "logs: max lines (default 40)" },
    grep: { type: "string", description: "logs: regular expression filter over the whole log, case-insensitive" },
  },
  required: ["op"],
} as const;

const DESCRIPTION = [
  "Run long-running or interactive commands in tmux (window agent-<name>); the user can watch them.",
  "start returns at once. When the process exits (or prints a line matching `notify`) you are told so without its output; do not poll.",
  "Read output with logs + grep and few lines; never dump whole logs. Logs of finished processes stay readable. Silence is not completion: only the exit report is.",
  "Secrets: pass {ENV_VAR: name or request handle} in start's `secrets`; their values are masked in all output.",
  "stop servers and watchers once no longer needed.",
].join(" ");

/** The `terminal` tool over `options`; exits and `notify` matches are reported from `canReport` on. */
export function createProcessTools(deps: ToolDeps, options: ProcessToolsOptions, canReport: Promise<void> = Promise.resolve()): ProcessTools {
  const secretsByRun = new Map<string, Record<string, string>>();
  const reportedRunningCounts = new Map<SessionId, number>();
  /** Runs by run key that still run or whose exit the agent does not know yet. */
  const openRuns = new Map<string, RunRecord>();
  const startingRunKeys = new Set<string>();
  /** Every session with a run, so one with only finished runs gets its null status line too. */
  const sessionsWithRuns = new Set<SessionId>();
  const endedSessions = new Set<SessionId>();
  const runsWithExitShown = new WeakSet<RunRecord>();
  const retries = new WeakMap<RunRecord, Retry>();
  const agentReports = new Map<SessionId, Promise<void>>();
  let runningPoll: Promise<void> | undefined;

  const tmux = async (args: string[]): Promise<string> => {
    const { stdout } = await execFileAsync("tmux", ["-S", options.tmuxSocketPath, ...args], { env: commandEnvironment() });
    return stdout;
  };
  const sessionDirectory = (session: SessionId) => join(options.stateDirectory, tmuxSessionOf(session));
  const runKey = (session: SessionId, name: string) => `${tmuxSessionOf(session)}/${name}`;
  const maskFor = (session: SessionId, name: string) => (text: string) => maskText(text, replacementsOf(secretsByRun.get(runKey(session, name)) ?? {}));

  /** Whether `record` is still the run of its name, in a session that exists. */
  const isOpen = (record: RunRecord) => openRuns.get(runKey(record.session, record.name)) === record && !endedSessions.has(record.session);

  /** Window ids by `<tmux session>/<window name>` of every live window on the socket; rejects when tmux gave no answer. */
  async function liveWindows(): Promise<Map<string, string>> {
    const listing = await tmux(["list-windows", "-a", "-F", "#{session_name}/#{window_name}\t#{window_id}"]).catch((error: unknown) => {
      if (isNoServerAnswer(error)) return "";
      throw new Error(`tmux could not list its windows: ${errorMessage(error)}`);
    });
    const entries = listing.split("\n").filter(Boolean).map((line) => line.split("\t") as [string, string]);
    return new Map(entries);
  }

  async function listWindows(): Promise<WindowListing> {
    const openedRuns = new Map(openRuns);
    return { openedRuns, windowIds: await liveWindows() };
  }

  async function runState(record: RunRecord, paths: RunPaths, { windowIds, openedRuns }: WindowListing): Promise<RunState> {
    const exit = await readIfPresent(paths.exit);
    if (exit !== undefined) return { isRunning: false, exit: exit.trim() };
    const isWindowAlive = windowIds.has(`${tmuxSessionOf(record.session)}/${WINDOW_PREFIX}${record.name}`);
    const key = runKey(record.session, record.name);
    const openedRun = openedRuns.get(key);
    const wasOpenedBeforeListing = openedRun !== undefined && openRuns.get(key) === openedRun;
    const isWithinGrace = Date.now() - record.startedAt < LOST_GRACE_MS;
    if (isWindowAlive || !wasOpenedBeforeListing || isWithinGrace) return { isRunning: true };
    // No window and no exit code: the tmux server died (e.g. a reboot); recorded so it is reported once
    await writeFile(paths.exit, "lost\n");
    return { isRunning: false, exit: "lost" };
  }

  async function sessionRecords(directory: string): Promise<RunRecord[]> {
    const fileNames = await readdir(directory).catch(() => [] as string[]);
    const recordNames = fileNames.filter((fileName) => fileName.endsWith(".json"));
    return Promise.all(recordNames.map(async (fileName) => JSON.parse(await readFile(join(directory, fileName), "utf8")) as RunRecord));
  }

  function watchRun(record: RunRecord): void {
    openRuns.set(runKey(record.session, record.name), record);
    sessionsWithRuns.add(record.session);
  }

  async function watchRecordedRuns(): Promise<void> {
    const entries = await readdir(options.stateDirectory).catch(() => [] as string[]);
    const sessionFolders = entries.filter((entry) => entry.startsWith(SESSION_FOLDER_PREFIX));
    for (const folder of sessionFolders) {
      const records = await sessionRecords(join(options.stateDirectory, folder)).catch((error: unknown) => {
        logFailure(`reading the runs in ${folder}`)(error);
        return [];
      });
      records.forEach(watchRun);
    }
  }

  async function workingDirectory(session: SessionId, cwd: string | undefined): Promise<string> {
    const workspace = await deps.sessionWorkspace(session);
    if (workspace === undefined && cwd === undefined) throw new Error("start needs `cwd`: this session has no workspace");
    const directory = resolve(workspace ?? "/", cwd ?? ".");
    const isDirectory = await stat(directory).then((entry) => entry.isDirectory(), () => false);
    if (!isDirectory) throw new Error(`cwd ${directory} is no directory`);
    return directory;
  }

  async function resolveSecrets(secrets: Json | undefined, context: ToolContext): Promise<Record<string, string>> {
    if (secrets === undefined) return {};
    if (typeof secrets !== "object" || secrets === null || Array.isArray(secrets)) {
      throw new Error("`secrets` must be an object {ENV_VAR: secret name or request handle}");
    }
    const values: Record<string, string> = {};
    for (const [variable, secret] of Object.entries(secrets)) {
      if (!VARIABLE_PATTERN.test(variable)) throw new Error(`secret variable ${variable} must match ${VARIABLE_PATTERN.source}`);
      if (typeof secret !== "string") throw new Error(`secret ${variable} must name a secret or request handle`);
      try {
        values[variable] = await deps.secrets.resolve(context.session, context.role, secret);
      } catch (error) {
        throw new Error(`secret ${variable} (${secret}) is not available: ${errorMessage(error)}`);
      }
    }
    return values;
  }

  async function openWindow(session: SessionId, name: string, cwd: string): Promise<void> {
    const tmuxSession = tmuxSessionOf(session);
    // Bun would load the working directory's `.env` files, and the command would inherit what they set
    const runner = [process.execPath, "--no-env-file", import.meta.path, RUNNER_FLAG, sessionDirectory(session), name];
    const hasSession = await tmux(["has-session", "-t", `=${tmuxSession}`]).then(() => true, () => false);
    if (hasSession) {
      await tmux(["new-window", "-d", "-t", `=${tmuxSession}:`, "-n", `${WINDOW_PREFIX}${name}`, "-c", cwd, ...runner]);
      return;
    }
    await mkdir(dirname(options.tmuxSocketPath), { recursive: true, mode: 0o700 });
    const newSession = ["tmux", "-S", options.tmuxSocketPath, "new-session", "-d", "-s", tmuxSession, "-n", `${WINDOW_PREFIX}${name}`, "-c", cwd, ...runner];
    const command = options.isolateFromService ? inUserScope(newSession) : newSession;
    // The tmux server hands its environment to every shell: never genai-host's tokens and provider keys
    await execFileAsync(command[0], command.slice(1), { env: commandEnvironment() });
  }

  async function start(input: ToolInput, context: ToolContext): Promise<string> {
    const name = requireName(input);
    const command = requireString(input, "command");
    const notify = optionalString(input, "notify");
    if (notify !== undefined) compilePattern(notify, "notify");
    const cwd = await workingDirectory(context.session, optionalString(input, "cwd"));
    const windows = await liveWindows();
    if (windows.has(`${tmuxSessionOf(context.session)}/${WINDOW_PREFIX}${name}`)) {
      throw new Error(`agent-${name} is already running; stop it or pick another name`);
    }
    const secrets = await resolveSecrets(input.secrets, context);
    await recordedRunsWatched;

    const directory = sessionDirectory(context.session);
    const paths = runPaths(directory, name);
    const record: RunRecord = { session: context.session, role: context.role, name, command, cwd, notify: notify ?? null, startedAt: Date.now() };
    const key = runKey(context.session, name);
    requireNotStarting(context.session, name);
    startingRunKeys.add(key);
    try {
      await mkdir(directory, { recursive: true, mode: 0o700 });
      // Ends the earlier run of the name first: no pass may report it, or take it for lost once its files are gone
      openRuns.delete(key);
      await Promise.all([paths.exit, paths.reported, paths.notifyOffset, paths.log].map((path) => rm(path, { force: true })));
      await writeFile(paths.log, "", { mode: 0o600 });
      if (notify !== undefined) await writeAtomically(paths.notifyOffset, "0");
      await writeFile(paths.record, JSON.stringify(record), { mode: 0o600 });
      secretsByRun.set(key, secrets);

      await handOffSecrets(paths.socket, secrets, () => openWindow(context.session, name, cwd));
      watchRun(record);
    } catch (error) {
      await discardFailedStart(context.session, name, paths);
      throw error;
    } finally {
      startingRunKeys.delete(key);
    }
    const attach = `tmux -S ${options.tmuxSocketPath} attach -t ${tmuxSessionOf(context.session)}`;
    return `started agent-${name} in ${cwd}. The user can watch with \`${attach}\`. You are woken when it exits.`;
  }

  function requireNotStarting(session: SessionId, name: string): void {
    if (startingRunKeys.has(runKey(session, name))) throw new Error(`agent-${name} is still being started; try again once it runs`);
  }

  async function discardFailedStart(session: SessionId, name: string, paths: RunPaths): Promise<void> {
    secretsByRun.delete(runKey(session, name));
    try {
      const windowId = (await liveWindows()).get(`${tmuxSessionOf(session)}/${WINDOW_PREFIX}${name}`);
      if (windowId !== undefined) await tmux(["kill-window", "-t", windowId]);
    } catch (error) {
      logFailure(`closing the window of the failed start of agent-${name}`)(error);
    }
    await Promise.all(Object.values(paths).map((path) => rm(path, { force: true })));
  }

  async function logs(input: ToolInput, context: ToolContext): Promise<string> {
    const name = requireName(input);
    const paths = runPaths(sessionDirectory(context.session), name);
    const raw = await readIfPresent(paths.log);
    if (raw === undefined) throw new Error(`no run agent-${name} in this session`);
    const lineCount = optionalNumber(input, "lines") ?? DEFAULT_LOG_LINES;
    const grep = optionalString(input, "grep");
    const pattern = grep === undefined ? undefined : compilePattern(grep, "grep");
    const lines = plainLines(raw).filter((line) => pattern === undefined || pattern.test(line));
    const shown = maskFor(context.session, name)(lines.slice(-lineCount).join("\n"));
    return capToLastChars(shown) || "(no output)";
  }

  async function requireWritableSession(session: SessionId, operationName: string): Promise<void> {
    if (!(await deps.isReadOnlySession(session))) return;
    throw new Error(
      `${operationName} is refused: this session only reads the repository's main checkout, and a terminal process could change it. ` +
        "Call `request_worktree` with your task to go on in a worktree; logs, list and stop work here",
    );
  }

  async function requireWindow(session: SessionId, name: string): Promise<string> {
    const windowId = (await liveWindows()).get(`${tmuxSessionOf(session)}/${WINDOW_PREFIX}${name}`);
    if (windowId === undefined) throw new Error(`agent-${name} is not running`);
    return windowId;
  }

  async function send(input: ToolInput, context: ToolContext): Promise<string> {
    const windowId = await requireWindow(context.session, requireName(input));
    await tmux(["send-keys", "-t", windowId, "-l", "--", requireString(input, "text")]);
    await tmux(["send-keys", "-t", windowId, "Enter"]);
    return "sent";
  }

  async function keys(input: ToolInput, context: ToolContext): Promise<string> {
    const windowId = await requireWindow(context.session, requireName(input));
    const keyNames = requireString(input, "text").split(/\s+/).filter(Boolean);
    await tmux(["send-keys", "-t", windowId, ...keyNames]);
    return "sent";
  }

  async function stop(input: ToolInput, context: ToolContext): Promise<string> {
    const name = requireName(input);
    const paths = runPaths(sessionDirectory(context.session), name);
    if ((await readIfPresent(paths.record)) === undefined) throw new Error(`no run agent-${name} in this session`);
    requireNotStarting(context.session, name);
    const windowId = (await liveWindows()).get(`${tmuxSessionOf(context.session)}/${WINDOW_PREFIX}${name}`);
    // The exit arrives in this result: written before it happens, so no pass reports it too
    await writeFile(paths.reported, "");
    await rm(paths.notifyOffset, { force: true });
    if (windowId !== undefined) {
      try {
        await endWindow(windowId, paths.exit);
      } catch (error) {
        await rm(paths.reported, { force: true });
        throw error;
      }
    }
    const exit = (await readIfPresent(paths.exit))?.trim() ?? "stopped";
    if (exit === "stopped") await writeFile(paths.exit, "stopped\n");
    const tail = maskFor(context.session, name)(plainLines((await readIfPresent(paths.log)) ?? "").slice(-TAIL_LINES).join("\n"));
    return capToLastChars(`agent-${name} ${describeExit(exit)}. Last lines:\n${tail}`);
  }

  /** Interrupt the run in the window, then close it; rejects when the run may still be there. */
  async function endWindow(windowId: string, exitPath: string): Promise<void> {
    await tmux(["send-keys", "-t", windowId, "C-c"]).catch(() => "");
    await waitForFile(exitPath, STOP_GRACE_MS);
    try {
      await tmux(["kill-window", "-t", windowId]);
    } catch (error) {
      const hasExited = (await readIfPresent(exitPath)) !== undefined;
      if (hasExited) return;
      const isWindowLeft = [...(await liveWindows()).values()].includes(windowId);
      if (isWindowLeft) throw error;
    }
  }

  async function list(context: ToolContext): Promise<string> {
    const directory = sessionDirectory(context.session);
    await recordedRunsWatched;
    const listing = await listWindows();
    const rows = await Promise.all(
      (await sessionRecords(directory)).map(async (record) => {
        const state = await runState(record, runPaths(directory, record.name), listing);
        return `agent-${record.name}\t${state.isRunning ? "running" : describeExit(state.exit)}\t${record.cwd}`;
      }),
    );
    return rows.join("\n") || "no processes";
  }

  async function showExitToUser({ record, exit }: EndedRun, paths: RunPaths): Promise<void> {
    const mask = maskFor(record.session, record.name);
    if (exit !== "0") {
      const notice = mask(`${record.name} ${describeExit(exit)}`);
      await deps.notifyError(record.session, notice).catch(logFailure(`notice for agent-${record.name}`));
    }
    const lastLines = plainLines((await readIfPresent(paths.log)) ?? "").slice(-TAIL_LINES).join("\n");
    const content = { type: "processExit", process: processName(record), exit, output: capToLastChars(mask(lastLines)) };
    const part = { session: record.session, role: record.role, tool: TOOL_NAME, at: new Date().toISOString(), content };
    await deps.publishUiPart(part).catch(logFailure(`exit output of agent-${record.name}`));
  }

  /** Asks the agent to react to the exit; a session that takes no injected context gets the wake line. */
  async function tellAgentOfExit({ record, exit }: EndedRun): Promise<void> {
    const mask = maskFor(record.session, record.name);
    const name = processName(record);
    const how = describeExit(exit);
    const context: InjectedContext = {
      text: mask(`Background process ${name} ${how}. Read its output with the terminal tool: op logs, name "${record.name}" (grep, lines).`),
      summary: mask(`${name} ${how}`),
      outcome: exit === "0" ? "success" : "error",
      source: { kind: "process", name },
      react: true,
      key: `terminal-exit:${record.name}:${record.startedAt}`,
    };
    try {
      await deps.injectContext(record.session, context);
    } catch (error) {
      if (!isSessionClosedToInjection(error)) throw error;
      const line = mask(`${name} ${how}. Read its output with terminal logs (grep, lines).`);
      await deps.wake(record.session, toWakeLine(line));
    }
  }

  async function isEngineAnswering(session: SessionId): Promise<boolean> {
    return deps.sessionWorkspace(session).then(
      () => true,
      () => false,
    );
  }

  /** Whether `send` is done with: it reached the agent, or was refused for good. Otherwise `record` waits for its next try. */
  async function reachAgent(record: RunRecord, what: string, send: () => Promise<void>): Promise<boolean> {
    try {
      await send();
    } catch (error) {
      logFailure(what)(error);
      if (isTransientEngineError(error)) {
        const previous = retries.get(record);
        const isRefusal = isUnavailableError(error) && (await isEngineAnswering(record.session));
        const refusalCount = (previous?.refusalCount ?? 0) + (isRefusal ? 1 : 0);
        const firstRefusedAt = previous?.firstRefusedAt ?? (isRefusal ? Date.now() : null);
        const isRefusedOften = isRefusal && refusalCount >= MAX_UNAVAILABLE_REFUSALS;
        const isRefusedLong = firstRefusedAt !== null && Date.now() - firstRefusedAt >= (options.minRefusalSpanMs ?? 0);
        if (!(isRefusedOften && isRefusedLong)) {
          const delayMs = previous === undefined ? options.pollIntervalMs : Math.min(2 * previous.delayMs, MAX_RETRY_DELAY_MS);
          retries.set(record, { delayMs, dueAt: Date.now() + delayMs, refusalCount, firstRefusedAt });
          return false;
        }
      }
    }
    retries.delete(record);
    return true;
  }

  function isWaitingForRetry(record: RunRecord): boolean {
    const retry = retries.get(record);
    return retry !== undefined && Date.now() < retry.dueAt;
  }

  function settleRun(record: RunRecord): void {
    const key = runKey(record.session, record.name);
    openRuns.delete(key);
    secretsByRun.delete(key);
  }

  async function reportExitToAgent(run: EndedRun): Promise<void> {
    const { record } = run;
    const { reported } = runPaths(sessionDirectory(record.session), record.name);
    // The reports before this one may have taken long: the run may be stopped or replaced by now
    const isReported = (await readIfPresent(reported)) !== undefined;
    if (isReported || !isOpen(record)) return;
    const isDone = await reachAgent(record, `exit report of ${processName(record)}`, () => tellAgentOfExit(run));
    if (!isDone || !isOpen(record)) return;
    await writeFile(reported, "");
    if (isOpen(record)) settleRun(record);
  }

  /** Reports `runs` one after another in the background: a busy agent takes a report only between its tool calls. */
  function reportExitsToAgent(session: SessionId, runs: EndedRun[]): void {
    if (runs.length === 0 || agentReports.has(session)) return;
    const reportInTurn = async () => {
      for (const run of runs) await reportExitToAgent(run).catch(logFailure(`recording the exit report of ${processName(run.record)}`));
    };
    agentReports.set(session, reportInTurn().finally(() => agentReports.delete(session)));
  }

  async function checkNotify(record: RunRecord, paths: RunPaths): Promise<void> {
    if (record.notify === null || isWaitingForRetry(record)) return;
    const storedOffset = await readIfPresent(paths.notifyOffset);
    // Without a stored offset it is unknown which lines the agent was told of: watched from the log's end
    const offset = storedOffset === undefined ? (await stat(paths.log)).size : Number(storedOffset);
    const newOutput = await readFrom(paths.log, offset);
    const completeOutput = newOutput.subarray(0, newOutput.lastIndexOf(0x0a) + 1);
    if (completeOutput.length === 0 && storedOffset !== undefined) return;

    const pattern = compilePattern(record.notify, "notify");
    const matchCount = plainLines(completeOutput.toString("utf8")).filter((line) => pattern.test(line)).length;
    if (!isOpen(record)) return;
    if (matchCount > 0) {
      const line = `agent-${record.name} printed ${matchCount} line(s) matching /${record.notify}/ and is still running. Read them with terminal logs (grep).`;
      const wakeLine = toWakeLine(maskFor(record.session, record.name)(line));
      const isDone = await reachAgent(record, `notify wake for agent-${record.name}`, () => deps.wake(record.session, wakeLine));
      if (!isDone || !isOpen(record)) return;
    }
    await writeAtomically(paths.notifyOffset, String(offset + completeOutput.length));
  }

  function reportRunningCount(session: SessionId, count: number): void {
    if (endedSessions.has(session) || reportedRunningCounts.get(session) === count) return;
    try {
      deps.status(session, STATUS_KEY, count > 0 ? `${count} running` : null);
      reportedRunningCounts.set(session, count);
    } catch (error) {
      // Not recorded as reported: the next pass tries again
      console.error(`terminal: status line of ${session} not set: ${errorMessage(error)}`);
    }
  }

  async function pollOnce(): Promise<void> {
    await canReport;
    await recordedRunsWatched;
    let listing: WindowListing = { windowIds: new Map(), openedRuns: new Map() };
    try {
      if (openRuns.size > 0) listing = await listWindows();
    } catch (error) {
      logFailure("this pass of the watcher")(error);
      return;
    }
    const runsBySession = Map.groupBy(listing.openedRuns, ([, record]) => record.session);
    await Promise.all([...sessionsWithRuns].map((session) => watchSession(session, runsBySession.get(session) ?? [], listing)));
  }

  async function watchSession(session: SessionId, runs: [string, RunRecord][], listing: WindowListing): Promise<void> {
    let runningCount = 0;
    const endedRuns: EndedRun[] = [];
    for (const [, record] of runs) {
      // A `start` during the pass may have taken over the name and its files
      if (!isOpen(record)) continue;
      const paths = runPaths(sessionDirectory(record.session), record.name);
      try {
        const state = await runState(record, paths, listing);
        if (state.isRunning) {
          runningCount += 1;
          await checkNotify(record, paths);
          continue;
        }
        const isReported = (await readIfPresent(paths.reported)) !== undefined;
        if (!isOpen(record)) continue;
        if (isReported) {
          settleRun(record);
          continue;
        }
        const endedRun = { record, exit: state.exit };
        if (!runsWithExitShown.has(record)) {
          runsWithExitShown.add(record);
          await showExitToUser(endedRun, paths);
        }
        if (!isWaitingForRetry(record)) endedRuns.push(endedRun);
      } catch (error) {
        console.error(`terminal: watching agent-${record.name} of ${record.session} failed: ${errorMessage(error)}`);
      }
    }
    reportExitsToAgent(session, endedRuns);
    reportRunningCount(session, runningCount);
  }

  const recordedRunsWatched = watchRecordedRuns();

  const watchRuns = (): Promise<void> => {
    runningPoll ??= pollOnce().finally(() => {
      runningPoll = undefined;
    });
    return runningPoll;
  };
  const poll = async (): Promise<void> => {
    await watchRuns();
    await Promise.all(agentReports.values());
  };
  const timer = setInterval(() => void watchRuns(), options.pollIntervalMs);

  async function endSession(session: SessionId): Promise<void> {
    endedSessions.add(session);
    try {
      await endWindows(tmuxSessionOf(session));
    } finally {
      // A pass under way may still write into the folder and mask with the secrets
      await watchRuns();
      forgetSession(session);
      await rm(sessionDirectory(session), { recursive: true, force: true });
    }
  }

  async function endWindows(tmuxSession: string): Promise<void> {
    const paneProcessIds = await tmux(["list-panes", "-s", "-t", `=${tmuxSession}:`, "-F", "#{pane_pid}"]).catch(() => "");
    // Taken before the hangup: a child whose parent it ends can no longer be found
    const processIds = await withDescendants(new Set(paneProcessIds.split("\n").filter(Boolean).map(Number)));
    if (processIds.size === 0) return;
    await tmux(["kill-session", "-t", `=${tmuxSession}`]).catch(logFailure(`ending tmux session ${tmuxSession}`));
    const hangupSurvivors = await survivorsAfter(processIds, options.hangupGraceMs ?? STOP_GRACE_MS);
    hangupSurvivors.forEach(killProcess);
    const killSurvivors = await survivorsAfter(hangupSurvivors, KILL_TIMEOUT_MS);
    if (killSurvivors.size > 0) throw new Error(`processes ${[...killSurvivors].join(", ")} of ${tmuxSession} are still running`);
  }

  function forgetSession(session: SessionId): void {
    const runKeyPrefix = runKey(session, "");
    for (const runs of [openRuns, secretsByRun]) {
      const sessionKeys = [...runs.keys()].filter((key) => key.startsWith(runKeyPrefix));
      sessionKeys.forEach((key) => runs.delete(key));
    }
    sessionsWithRuns.delete(session);
    reportedRunningCounts.delete(session);
  }

  const operations: Record<string, (input: ToolInput, context: ToolContext) => Promise<string>> = {
    start,
    logs,
    send,
    keys,
    stop,
    list: (_input, context) => list(context),
  };

  const tool: Tool = {
    name: TOOL_NAME,
    description: DESCRIPTION,
    inputSchema: INPUT_SCHEMA as unknown as Tool["inputSchema"],
    async call(input, context) {
      const operationName = String(input.op);
      const operation = operations[operationName];
      if (operation === undefined) throw new Error(`op must be one of ${Object.keys(operations).join(", ")}`);
      if (OPERATIONS_REFUSED_WHILE_READING.has(operationName)) await requireWritableSession(context.session, operationName);
      const text = await operation(input, context).finally(async () => {
        // The session was deleted meanwhile: a `start` may have left a process and files behind its cleanup
        if (endedSessions.has(context.session)) await endSession(context.session).catch(logFailure(`cleanup of deleted ${context.session}`));
      });
      if (input.op === "start" || input.op === "stop") void watchRuns();
      return { text };
    },
  };

  return { tools: [tool], poll, endSession, close: () => clearInterval(timer) };
}

type ToolInput = { [key: string]: Json };

function runPaths(directory: string, name: string): RunPaths {
  const base = join(directory, name);
  return {
    record: `${base}.json`,
    log: `${base}.log`,
    exit: `${base}.exit`,
    reported: `${base}.reported`,
    notifyOffset: `${base}.notify-offset`,
    socket: `${base}.sock`,
    fifo: `${base}.fifo`,
  };
}

function requireName(input: ToolInput): string {
  const name = requireString(input, "name");
  if (!NAME_PATTERN.test(name)) throw new Error("name may only hold letters, digits, . _ - (at most 64)");
  return name;
}

function requireString(input: ToolInput, key: string): string {
  const value = optionalString(input, key);
  if (value === undefined || value === "") throw new Error(`${String(input.op)} needs \`${key}\``);
  return value;
}

function optionalString(input: ToolInput, key: string): string | undefined {
  const value = input[key];
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "string") throw new Error(`\`${key}\` must be a string`);
  return value;
}

function optionalNumber(input: ToolInput, key: string): number | undefined {
  const value = input[key];
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "number" || !Number.isInteger(value) || value < 1) throw new Error(`\`${key}\` must be a positive integer`);
  return value;
}

function compilePattern(source: string, key: string): RegExp {
  try {
    return new RegExp(source, "i");
  } catch (error) {
    throw new Error(`\`${key}\` is no valid regular expression: ${errorMessage(error)}`);
  }
}

function processName(record: RunRecord): string {
  return `${WINDOW_PREFIX}${record.name}`;
}

function isSessionClosedToInjection(error: unknown): boolean {
  // `conflict`: a terminal Pi holds the session, whose extension hears the wake line
  return error instanceof EngineError && (error.code === "unsupported" || error.code === "not_found" || error.code === "conflict");
}

function isUnavailableError(error: unknown): boolean {
  return error instanceof EngineError && error.code === "unavailable";
}

function isTransientEngineError(error: unknown): boolean {
  // `client_outdated`: genai-host's restart onto the engine's version reports the exit
  const isVersionMismatch = error instanceof EngineError && (error.code === "outdated" || error.code === "client_outdated");
  return isUnavailableError(error) || isVersionMismatch;
}

function describeExit(exit: string): string {
  if (exit === "lost") return "was lost (its tmux window is gone without an exit code)";
  if (exit === "stopped") return "was stopped";
  return `exited ${exit}`;
}

function toWakeLine(text: string): string {
  const line = text.replace(/\s+/g, " ").trim();
  return line.length > MAX_WAKE_CHARS ? `${line.slice(0, MAX_WAKE_CHARS - 1)}…` : line;
}

function capToLastChars(text: string): string {
  return text.length > MAX_RESULT_CHARS ? `…[cut to last ${MAX_RESULT_CHARS} chars]\n${text.slice(-MAX_RESULT_CHARS)}` : text;
}

const ESCAPE_SEQUENCES = [
  /\x1b\[[0-9;?<=>]*[ -/]*[@-~]/g,
  /\x1b\][^\x07\x1b]*(\x07|\x1b\\)/g,
  /\x1b[()][0-9A-Za-z]/g,
  /\x1b[=>78]/g,
];

/** Plain text for agents: no escape sequences, and of a `\r`-redrawn line (progress bar) only what it ended as. */
function plainLines(raw: string): string[] {
  const text = ESCAPE_SEQUENCES.reduce((current, pattern) => current.replace(pattern, ""), raw);
  const lines = text.split("\n").map((line) => line.replace(/\r+$/, "").split("\r").at(-1)!);
  if (lines.at(-1) === "") lines.pop();
  return lines;
}

/** A marker naming the variable for each value and each line of a multi-line value, longest first. */
function replacementsOf(secrets: Record<string, string>): Replacement[] {
  const replacements = Object.entries(secrets).flatMap(([variable, value]) => {
    const marker = `[secret ${variable}]`;
    const lines = value.split(/\r?\n/).filter((line) => line !== "" && line !== value);
    return [value, ...lines].filter(Boolean).map((part) => ({ value: part, marker }));
  });
  return replacements.sort((first, second) => second.value.length - first.value.length);
}

function maskText(text: string, replacements: Replacement[]): string {
  return replacements.reduce((current, { value, marker }) => current.split(value).join(marker), text);
}

async function readFrom(path: string, offset: number): Promise<Buffer> {
  const file = await open(path, "r");
  try {
    const length = Math.max(0, (await file.stat()).size - offset);
    const buffer = Buffer.alloc(length);
    await file.read(buffer, 0, length, offset);
    return buffer;
  } finally {
    await file.close();
  }
}

async function waitForFile(path: string, timeoutMs: number): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline && (await readIfPresent(path)) === undefined) await Bun.sleep(STOP_CHECK_MS);
}

/** `rootIds` still alive, with every process in the kernel session of one or descending from one. */
async function withDescendants(rootIds: ReadonlySet<number>): Promise<Set<number>> {
  if (rootIds.size === 0) return new Set();
  const { stdout } = await execFileAsync("ps", ["-eo", "pid=,ppid=,sid=,stat="], { env: commandEnvironment() });
  const rows = stdout.split("\n").filter(Boolean).map((line) => line.trim().split(/\s+/));
  const liveProcesses = rows
    .filter(([, , , state]) => !state!.startsWith("Z"))
    .map(([id, parentId, kernelSessionId]) => ({ id: Number(id), parentId: Number(parentId), kernelSessionId: Number(kernelSessionId) }));

  const familyIds = new Set(rootIds);
  let knownCount: number;
  do {
    knownCount = familyIds.size;
    for (const { id, parentId, kernelSessionId } of liveProcesses) {
      if (familyIds.has(parentId) || familyIds.has(kernelSessionId)) familyIds.add(id);
    }
  } while (familyIds.size > knownCount);
  return new Set(liveProcesses.map(({ id }) => id).filter((id) => familyIds.has(id)));
}

/** The processes of `withDescendants(processIds)` left once all are gone or `timeoutMs` is over. */
async function survivorsAfter(processIds: ReadonlySet<number>, timeoutMs: number): Promise<Set<number>> {
  const deadline = Date.now() + timeoutMs;
  let survivors = await withDescendants(processIds);
  while (survivors.size > 0 && Date.now() < deadline) {
    await Bun.sleep(STOP_CHECK_MS);
    survivors = await withDescendants(processIds);
  }
  return survivors;
}

function killProcess(processId: number): void {
  try {
    process.kill(processId, "SIGKILL");
  } catch (error) {
    // Logged only, so the others are killed too; one that lives on fails the caller's check
    const isAlreadyGone = (error as NodeJS.ErrnoException).code === "ESRCH";
    if (!isAlreadyGone) logFailure(`killing process ${processId}`)(error);
  }
}

function isNoServerAnswer(error: unknown): boolean {
  return NO_SERVER_ANSWER.test((error as { stderr?: string }).stderr ?? "");
}

function logFailure(what: string): (error: unknown) => void {
  return (error) => console.error(`terminal: ${what} failed: ${errorMessage(error)}`);
}

/** Serves `secrets` once on an owner-only Unix socket while `openWindow` starts the runner that reads them. */
async function handOffSecrets(socketPath: string, secrets: Record<string, string>, openWindow: () => Promise<void>): Promise<void> {
  await rm(socketPath, { force: true });
  let markHandedOff: () => void = () => {};
  const handedOff = new Promise<void>((resolveHandOff) => (markHandedOff = resolveHandOff));
  const server = createServer((socket) => {
    socket.end(JSON.stringify(secrets));
    markHandedOff();
  });
  await new Promise<void>((resolveListen, rejectListen) => {
    server.once("error", rejectListen);
    server.listen(socketPath, resolveListen);
  });
  try {
    await chmod(socketPath, 0o600);
    await openWindow();
    const timeout = Bun.sleep(SECRET_HANDOFF_TIMEOUT_MS).then(() => {
      throw new Error(`the process's runner did not start within ${SECRET_HANDOFF_TIMEOUT_MS} ms`);
    });
    await Promise.race([handedOff, timeout]);
  } finally {
    server.close();
    await rm(socketPath, { force: true });
  }
}

/** Runs the recorded command in its tmux window, writing its masked output and, once it ends, its exit code to the run's files. */
async function runInWindow(directory: string, name: string): Promise<void> {
  const paths = runPaths(directory, name);
  const record = JSON.parse(await readFile(paths.record, "utf8")) as RunRecord;
  const secrets = await receiveSecrets(paths.socket);
  const pane = process.env.TMUX_PANE;
  if (pane === undefined) throw new Error("the terminal runner must run inside a tmux pane");
  // C-c is meant for the process: the runner lives on to record its exit
  process.on("SIGINT", () => {});

  const heldFifo = await pipePaneToFifo(paths.fifo, pane);
  const outputCaptured = writeMaskedLog(paths, heldFifo, replacementsOf(secrets));
  const exitCode = await runCommand(record.command, { MEMORY_STORE_SESSION: record.session, ...secrets });
  process.stdout.write(`\n[process exited ${exitCode}]\n`);
  await Bun.sleep(PIPE_FLUSH_MS);
  spawnSync("tmux", ["pipe-pane", "-t", pane]);
  await Promise.race([outputCaptured, Bun.sleep(OUTPUT_DRAIN_TIMEOUT_MS)]);
  await writeFile(paths.exit, `${exitCode}\n`);
}

async function receiveSecrets(socketPath: string): Promise<Record<string, string>> {
  return new Promise((resolveSecrets, rejectSecrets) => {
    const chunks: Buffer[] = [];
    const socket = connect(socketPath);
    socket.on("data", (chunk: Buffer) => chunks.push(chunk));
    socket.on("end", () => resolveSecrets(JSON.parse(Buffer.concat(chunks).toString("utf8"))));
    socket.on("error", rejectSecrets);
  });
}

/** Sends the pane's output from now on to a new FIFO; answers a descriptor to close once SHELL_CONNECTED_MARK was read. */
async function pipePaneToFifo(fifo: string, pane: string): Promise<number> {
  await rm(fifo, { force: true });
  const fifoCreated = spawnSync("mkfifo", ["-m", "600", fifo]);
  if (fifoCreated.status !== 0) throw new Error(`mkfifo failed: ${fifoCreated.stderr}`);
  // Held open for the shell's first write: without it that finds no reader, or the reader an early end
  const heldFifo = openSync(fifo, "r+");
  const quotedFifo = shellQuote(fifo);
  // Opened read-write first, which never waits; `cat` holds the write end only, so no shell outlives the runner
  const copyToFifo = `exec 3<>${quotedFifo} >>${quotedFifo} 3>&-; echo; exec cat`;
  const piped = spawnSync("tmux", ["pipe-pane", "-t", pane, copyToFifo]);
  if (piped.status !== 0) throw new Error(`tmux pipe-pane failed: ${piped.stderr}`);
  return heldFifo;
}

/** Copies the FIFO's output into the log, masked; resolves once the pipe closed and all is written. */
async function writeMaskedLog(paths: RunPaths, heldFifo: number, replacements: Replacement[]): Promise<void> {
  // A value split across two chunks is caught by holding back the last (longest value - 1) characters
  const holdBackChars = Math.max(0, ...replacements.map(({ value }) => value.length - 1));
  const decoder = new StringDecoder("utf8");
  const log = createWriteStream(paths.log, { flags: "a" });
  let pending = "";
  let isShellConnected = false;
  for await (const chunk of createReadStream(paths.fifo)) {
    let output = chunk as Buffer;
    if (!isShellConnected) {
      isShellConnected = true;
      closeSync(heldFifo);
      output = output.subarray(SHELL_CONNECTED_MARK.length);
    }
    const masked = maskText(pending + decoder.write(output), replacements);
    const emitLength = Math.max(0, masked.length - holdBackChars);
    log.write(masked.slice(0, emitLength));
    pending = masked.slice(emitLength);
  }
  log.write(maskText(pending + decoder.end(), replacements));
  await new Promise<void>((resolveClose) => log.end(resolveClose));
  await rm(paths.fifo, { force: true });
}

async function runCommand(command: string, values: Record<string, string>): Promise<number> {
  const child = spawn("bash", ["-o", "pipefail", "-c", command], { stdio: "inherit", env: { ...commandEnvironment(), ...values } });
  return new Promise((resolveExit) => {
    child.on("error", (error) => {
      process.stderr.write(`could not start bash: ${error.message}\n`);
      resolveExit(127);
    });
    child.on("exit", (code, signal) => {
      const signalNumber = signal === null ? 0 : osConstants.signals[signal];
      resolveExit(code ?? 128 + signalNumber);
    });
  });
}

function shellQuote(text: string): string {
  return `'${text.replace(/'/g, `'\\''`)}'`;
}

if (import.meta.main && process.argv[2] === RUNNER_FLAG) {
  await runInWindow(process.argv[3]!, process.argv[4]!).catch(async (error: unknown) => {
    await appendFile(runPaths(process.argv[3]!, process.argv[4]!).log, `[gigachad terminal runner failed: ${errorMessage(error)}]\n`).catch(() => {});
    process.exit(1);
  });
}
