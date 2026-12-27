/**
 * The way out of a session's read-only view of its workspace, for the factory's own work.
 * - harness-bridge runs such a session under `bwrap --unshare-user`, the workspace mounted read-only (`pi/launch.ts`).
 *   Every process started from it inherits the view, a `systemd-run --scope` too; only what the user manager starts as a
 *   service runs outside, and that is how a command leaves here
 * - Two users: the entries `cli.ts` and `agent-call.ts` (`runCallOutsideView`) and `spawnDetached` of `spawn.ts`
 *   (`startRunnerOutsideView`). A command an agent chooses never goes through here: the session stays read-only
 * - The view shows as a user namespace of its own, which containers have too. So without a way out the call fails only
 *   where a repository is mounted read-only; elsewhere it goes on as it is
 * - The command starts through `ENTER_SCRIPT`, which names its pid on stderr and then becomes the command: without that
 *   line nothing ran, and what stands on stderr is systemd's reason
 * - A call's service ends itself with SIGTERM once its caller is gone: a killed caller (`cgroup.kill`) forwards nothing
 * - The service gets the caller's environment by name (`--setenv=NAME`), never a value on a command line, and none of the
 *   user manager's own variables. Names systemd refuses, such as exported bash functions, are left out
 * - `spawn.ts` imports it: it keeps to node built-ins and `control-group.ts`
 */
import { execFile, spawn, type ChildProcess } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { promisify } from "node:util";
import { userRuntimeDirectory } from "./control-group.ts";

type Environment = Record<string, string | undefined>;

/** The ids of the host's own user namespace: all of them, unchanged. */
const HOST_UID_MAP = /^\s*0\s+0\s+4294967295\s*$/;
/** The caller's pid, set for a call that was already started outside, which takes it out of its environment at once. */
const CALLER_PID_ENV = "FACTORY_OUTSIDE_VIEW_CALLER_PID";
const CALLER_POLL_MS = 500;
/** What systemd accepts as the name of a variable. */
const SYSTEMD_ENV_NAME = /^[A-Za-z_][A-Za-z0-9_]*$/;
const FORWARDED_SIGNALS = ["SIGINT", "SIGTERM", "SIGHUP"] as const;
const EXEC_POLL_MS = 5;

const STARTED_LINE = /^factory-outside-view-pid (\d+)\n/m;
/** Arguments: the log file that takes the command's output ("": the caller's stdout and stderr), the command. */
const ENTER_SCRIPT = `exec 3>&2
[ -z "$1" ] || exec >>"$1" 2>&1
shift
echo "factory-outside-view-pid $$" >&3
exec "$@" 3>&-`;

const SERVICE_OPTIONS = [
  ...["--user", "--pipe", "--quiet", "--collect", "--expand-environment=no"],
  // As in a scope: what the command started detached outlives it, and a closed pipe ends a writer.
  ...["--property=KillMode=process", "--property=IgnoreSIGPIPE=no"],
];
/** `oneshot`: any other service that a SIGINT or SIGTERM ended counts as successful, exit code 0. */
const CALL_OPTIONS = ["--wait", "--service-type=oneshot", "--slice-inherit"];

/** Whether this process lives in a user namespace of its own, as in a read-only view. */
export function resemblesReadOnlyView(): boolean {
  try {
    return !HOST_UID_MAP.test(readFileSync("/proc/self/uid_map", "utf8"));
  } catch {
    return false; // no Linux, so no bubblewrap
  }
}

function isInRepository(path: string): boolean {
  if (existsSync(join(path, ".git"))) return true;
  const parent = dirname(path);
  return parent !== path && isInRepository(parent);
}

/** The first read-only mount that lies in a git repository; undefined outside a read-only view. */
function readOnlyRepository(): string | undefined {
  const mounts = readFileSync("/proc/self/mountinfo", "utf8").split("\n").filter(Boolean);
  for (const mount of mounts) {
    const [, , , , escapedPath, options] = mount.split(" ");
    const path = escapedPath.replace(/\\([0-7]{3})/g, (_escape, octal: string) => String.fromCharCode(parseInt(octal, 8)));
    if (options.split(",").includes("ro") && isInRepository(path)) return path;
  }
  return undefined;
}

/** The names of the variables every service gets from the user manager; throws systemd's reason when it is out of reach. */
async function managerVariableNames(env: Environment): Promise<string[]> {
  const { stdout } = await promisify(execFile)("systemctl", ["--user", "show-environment"], { env: env as NodeJS.ProcessEnv });
  return stdout.split("\n").filter(Boolean).map((line) => line.slice(0, line.indexOf("=")));
}

/** The options that give a service `env` and nothing of the user manager's own, and the environment `systemd-run` reads it from. */
async function environmentOptions(env: Environment): Promise<{ options: string[]; systemdEnv: Environment }> {
  const systemdEnv = { ...env, XDG_RUNTIME_DIR: userRuntimeDirectory(env) };
  const isPassedOn = (name: string): boolean => env[name] !== undefined && SYSTEMD_ENV_NAME.test(name) && !(name === "XDG_RUNTIME_DIR" && env[name] === "");
  const passedOn = Object.keys(env).filter(isPassedOn);
  const managersOwn = (await managerVariableNames(systemdEnv)).filter((name) => !passedOn.includes(name));
  return { options: [...passedOn.map((name) => `--setenv=${name}`), `--property=UnsetEnvironment=${managersOwn.join(" ")}`], systemdEnv };
}

type OutsideCommand = { command: string[]; env: Environment; cwd: string; options: string[]; logPath?: string };
type OutsideProcess = {
  pid: number;
  systemdRun: ChildProcess;
  /** What the command wrote to stderr together with the line that names its pid. */
  firstErrorOutput: Buffer;
};

/** Starts the command as a service; throws the reason when nothing ran. */
async function startService({ command, env, cwd, options, logPath = "" }: OutsideCommand): Promise<OutsideProcess> {
  const environment = await environmentOptions(env);
  const argv = [...SERVICE_OPTIONS, ...options, ...environment.options, `--working-directory=${cwd}`, "--", "/bin/sh", "-c", ENTER_SCRIPT, "sh", logPath, ...command];
  const stdio = logPath === "" ? "inherit" : "ignore";
  // A process group of its own: a Ctrl-C of the terminal must not end `systemd-run`, which waits for the exit code.
  const systemdRun = spawn("systemd-run", argv, { detached: true, env: environment.systemdEnv as NodeJS.ProcessEnv, stdio: [stdio, stdio, "pipe"] });
  const stderr = systemdRun.stderr!;
  return new Promise((resolve, reject) => {
    // latin1 keeps every byte: the rest is passed on as it came.
    let head = "";
    const onData = (chunk: Buffer): void => {
      head += chunk.toString("latin1");
      const started = STARTED_LINE.exec(head);
      if (started === null) return;
      stderr.off("data", onData);
      stderr.pause();
      resolve({ pid: Number(started[1]), systemdRun, firstErrorOutput: Buffer.from(head.replace(STARTED_LINE, ""), "latin1") });
    };
    stderr.on("data", onData);
    systemdRun.once("error", reject);
    systemdRun.once("close", (code) => reject(new Error(head.trim() || `systemd-run exited ${code}`)));
  });
}

/** Starts the command outside the view; null where this only resembled one and the command can run here. */
async function startOutside(command: OutsideCommand): Promise<OutsideProcess | null> {
  try {
    return await startService(command);
  } catch (error) {
    const repository = readOnlyRepository();
    if (repository === undefined) return null;
    const cause = error instanceof Error ? error.message.trim() : String(error);
    throw new Error(`this session has a read-only view of ${repository}, and the user manager could not run the factory outside that view: ${cause}`);
  }
}

/** Resolves once `pid` runs its command instead of `ENTER_SCRIPT`, or ended: `lockRunner` knows a runner by its command line, which is empty for a moment. */
async function commandRuns(pid: number): Promise<void> {
  const isStarting = (): boolean => {
    try {
      const commandLine = readFileSync(`/proc/${pid}/cmdline`, "utf8");
      return commandLine === "" || commandLine.includes(ENTER_SCRIPT);
    } catch {
      return false;
    }
  };
  while (isStarting()) await new Promise((resolveTick) => setTimeout(resolveTick, EXEC_POLL_MS));
}

/**
 * Starts a runner outside the view, its output appended to `logPath`, in the unit `unitOptions` describe. Answers its own
 * pid, which leads a process group; null as `startOutside`.
 */
export async function startRunnerOutsideView(command: string[], env: Environment, logPath: string, cwd: string, unitOptions: string[]): Promise<number | null> {
  const outside = await startOutside({ command, env, cwd, options: unitOptions, logPath });
  if (outside === null) return null;
  outside.systemdRun.stderr!.destroy();
  outside.systemdRun.unref();
  await commandRuns(outside.pid);
  return outside.pid;
}

function signalOutside(pid: number, signal: NodeJS.Signals): void {
  try {
    process.kill(pid, signal);
  } catch {
    // ended already
  }
}

function endWithCaller(callerPid: string): void {
  const look = (): void => {
    if (!existsSync(`/proc/${callerPid}`)) process.kill(process.pid, "SIGTERM");
  };
  setInterval(look, CALLER_POLL_MS).unref();
}

/**
 * Called by an entry before it does its work: in a read-only view, runs this process's own command line again outside
 * and answers its exit code. Null: the caller does the work itself.
 * - stdin and stdout are the caller's own, stderr passes through; an abort reaches the process outside as the signal that
 *   came here, one that came before its start right after it
 * - In the process outside: watches for the end of its caller
 */
export async function runCallOutsideView(): Promise<number | null> {
  const callerPid = process.env[CALLER_PID_ENV];
  // What this process starts, such as an engine with new views, must not take it over.
  delete process.env[CALLER_PID_ENV];
  if (callerPid !== undefined) {
    endWithCaller(callerPid);
    return null;
  }
  if (!resemblesReadOnlyView()) return null;

  let outsidePid: number | undefined;
  const earlySignals: NodeJS.Signals[] = [];
  const forward = (signal: NodeJS.Signals): void => {
    if (outsidePid === undefined) earlySignals.push(signal);
    else signalOutside(outsidePid, signal);
  };
  for (const signal of FORWARDED_SIGNALS) process.on(signal, forward);
  try {
    const command = [process.execPath, ...process.argv.slice(1)];
    const outside = await startOutside({ command, env: { ...process.env, [CALLER_PID_ENV]: String(process.pid) }, cwd: process.cwd(), options: CALL_OPTIONS });
    if (outside === null) return null;
    outsidePid = outside.pid;
    for (const signal of earlySignals) signalOutside(outsidePid, signal);
    process.stderr.write(outside.firstErrorOutput);
    outside.systemdRun.stderr!.on("data", (chunk: Buffer) => process.stderr.write(chunk)).resume();
    return await new Promise((resolveExit) => outside.systemdRun.once("close", (code) => resolveExit(code ?? 1)));
  } finally {
    for (const signal of FORWARDED_SIGNALS) process.off(signal, forward);
  }
}
