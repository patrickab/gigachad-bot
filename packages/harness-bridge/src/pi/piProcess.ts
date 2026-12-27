// One Pi process in RPC mode (`pi --mode rpc`): LF-delimited JSON commands on its stdin, responses and events on its
// stdout (contract `pi-facts`, "RPC").
// - `request` sends a command with an id and resolves with the response's `data`; a response with `success: false`
//   rejects with Pi's error text. A process that exits rejects every open request; one sent after it exited rejects
//   at once
// - `send` writes one record as it is, for records Pi answers with none (`extension_ui_response`)
// - Every record without a matching response id is an event, handed to the listeners in stdout order
// - The process runs in its own process group: `close` ends stdin (Pi's orderly shutdown), then after a grace period
//   SIGTERM and SIGKILL to the whole group, so tools Pi started go with it
// - A read-only session's process is bwrap with Pi as its child in the same group (`launch.ts`): it exits with Pi. One
//   killed by a signal leaves its Pi running, writing a session the service holds for closed, so the rest of the group
//   is killed then
// - `exited` resolves once the process exited and every record it wrote was handed on: the child's `exit` can come
//   before its stdout is read to the end, so stdout's close is awaited, at most `STDOUT_DRAIN_MS`, since a grandchild
//   that inherited stdout may keep it open for good. Open requests are rejected only then, so a response already
//   written still arrives
// - stderr goes to the service's own stderr (its log)
// - Resource usage: each process starts in a systemd scope of its own (`systemd-run`, which execs it, so pid and
//   process group stay), whose control group counts it and all it starts, except what moves to a unit of its own. The
//   scope lies in the launch's slice, else in the starter's. Only a starter under the user's service manager can do that; else, or when
//   `systemd-run` or `systemctl` fails, the process starts plainly and its figures are null.
//   Trap: the scope takes the process out of the starter's unit, so limits set on that unit (not its slice) miss it,
//   and so does its end. The unit's `KillMode` says what that end must do:
//   - `process`, `none`: the scope has no tie to the unit, whose stop or restart ends neither service nor Pi
//   - `control-group`, `mixed`: the scope is `BindsTo` the unit (stop, kill, crash). A restart reaches no scope, so
//     the starter also kills the scope's control group when it exits
// - Performance records (`perf`): a session's process records how long it takes to run and then to answer its first
//   command, each once (`StartPhases`); one without a session, as the model lister's, records nothing
// Started by the service's live sessions (`service/liveSession.ts`) and the model lister (`service/models.ts`) from a
// launch of `launch.ts`.
import { spawn, type ChildProcess } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";

import type { ResourceUsage, SessionId } from "harness-bridge";
import { currentTrace, record, type Outcome } from "perf";

import type { PiLaunch } from "./launch";
import { LineSplitter } from "./wire/protocol";

/** A record Pi writes on stdout: an event, or a response to a command. */
export type PiRecord = { type: string; [field: string]: unknown };

const SHUTDOWN_GRACE_MS = 1000;
/** How long stdout is still read after the process exited, for the records it wrote before. */
const STDOUT_DRAIN_MS = 500;
const SYSTEMD_TIMEOUT_MS = 5000;
const KILL_MODES_ENDING_THE_GROUP = ["control-group", "mixed"];
const KILL_MODES_SPARING_THE_GROUP = ["process", "none"];
const CONTROL_GROUP_ROOT = "/sys/fs/cgroup";
const MICROSECONDS_PER_MS = 1000;

type PendingRequest = { resolve(data: unknown): void; reject(error: Error): void };

/** Records the phases of a session's process start as they end, under the trace that started it. */
class StartPhases {
  private openPhase: "process_spawn" | "agent_ready" | null = "process_spawn";
  private phaseStartedAt = performance.now();
  private readonly trace = currentTrace();

  constructor(private readonly session: SessionId | undefined) {}

  spawned(): void {
    this.endPhase("ok");
    this.openPhase = "agent_ready";
  }

  answered(): void {
    if (this.openPhase === "agent_ready") this.endPhase("ok");
  }

  /** Ends the phase the process did not get through; does nothing once it answered. */
  abandon(outcome: Outcome): void {
    this.endPhase(outcome);
  }

  private endPhase(outcome: Outcome): void {
    const name = this.openPhase;
    if (name === null) return;
    const now = performance.now();
    const ms = now - this.phaseStartedAt;
    this.openPhase = null;
    this.phaseStartedAt = now;
    if (this.session === undefined) return;
    record({ area: "session", name, ms, outcome, trace: this.trace, detail: { thread: this.session } });
  }
}

export class PiProcess {
  /**
   * Resolves with the exit code (`null` when a signal ended it) once the process is gone and every record it wrote
   * was handed on.
   */
  readonly exited: Promise<number | null>;
  private readonly child: ChildProcess;
  private readonly pendingRequests = new Map<string, PendingRequest>();
  private readonly eventListeners: ((event: PiRecord) => void)[] = [];
  private nextRequestId = 1;
  private hasExited = false;
  private isClosing = false;
  private readonly startPhases: StartPhases;
  private readonly startedAt = new Date().toISOString();
  /** The unit of the process's own control group; `null` when it has none. */
  private readonly scopeUnit: string | null;

  private constructor(plainLaunch: PiLaunch, session?: SessionId) {
    this.startPhases = new StartPhases(session);
    const { launch, scopeUnit } = inOwnScope(plainLaunch);
    this.scopeUnit = scopeUnit;
    this.child = spawn(launch.command, launch.args, {
      cwd: launch.cwd,
      env: launch.env,
      detached: true,
      stdio: ["pipe", "pipe", "inherit"],
    });
    this.child.once("spawn", () => this.startPhases.spawned());
    const lines = new LineSplitter();
    const stdout = this.child.stdout!;
    stdout.setEncoding("utf8");
    stdout.on("data", (chunk: string) => {
      for (const line of lines.push(chunk)) this.receive(line);
    });
    const stdoutClosed = new Promise<void>((resolve) => stdout.once("close", resolve));
    // A failed write to a gone process shows as its exit.
    this.child.stdin!.on("error", () => {});
    this.exited = new Promise((resolve) => {
      this.child.once("error", (error) => {
        console.error(`Pi process ${plainLaunch.command} could not start: ${error.message}`);
        this.finish();
        resolve(null);
      });
      this.child.once("exit", async (code, signal) => {
        this.hasExited = true;
        if (signal !== null) this.signalGroup("SIGKILL");
        await Promise.race([stdoutClosed, Bun.sleep(STDOUT_DRAIN_MS)]);
        stdout.destroy();
        this.finish();
        resolve(code);
      });
    });
  }

  /** `session`: the session the process runs, named in its performance records. */
  static start(launch: PiLaunch, session?: SessionId): PiProcess {
    return new PiProcess(launch, session);
  }

  get pid(): number | undefined {
    return this.child.pid;
  }

  get isRunning(): boolean {
    return !this.hasExited;
  }

  /** What the process and all it started used; `null` once it exited. */
  resourceUsage(): ResourceUsage | null {
    if (this.hasExited) return null;
    const group = this.ownControlGroup();
    const read = (file: string, pattern: RegExp = /^(\d+)$/m) => (group === null ? null : readFigure(join(group, file), pattern));
    const readCpuMs = (field: string) => {
      const microseconds = read("cpu.stat", new RegExp(`^${field} (\\d+)$`, "m"));
      return microseconds === null ? null : Math.round(microseconds / MICROSECONDS_PER_MS);
    };
    return {
      since: this.startedAt,
      cpuUserMs: readCpuMs("user_usec"),
      cpuSystemMs: readCpuMs("system_usec"),
      memoryBytes: read("memory.current"),
      memoryPeakBytes: read("memory.peak"),
      // The kernel's `pids` counts tasks: every thread of a process counts.
      processes: read("pids.current"),
      processesPeak: read("pids.peak"),
    };
  }

  /** The directory of the process's own control group; `null` without one, also before `systemd-run` moved it there. */
  private ownControlGroup(): string | null {
    const group = controlGroupOf(this.child.pid ?? "self");
    const isOwnScope = group !== null && basename(group) === this.scopeUnit;
    return isOwnScope ? group : null;
  }

  /** Sends `command` (its `type` and fields) and answers the response's `data`. */
  request<Data = unknown>(command: PiRecord): Promise<Data> {
    if (this.hasExited) return Promise.reject(new Error(`The Pi process has exited; ${command.type} was not sent`));
    const id = `harness-bridge-${this.nextRequestId++}`;
    return new Promise((resolve, reject) => {
      this.pendingRequests.set(id, { resolve: resolve as (data: unknown) => void, reject });
      this.child.stdin!.write(`${JSON.stringify({ ...command, id })}\n`);
    });
  }

  /** Writes `record` as it is, without an id and without awaiting a response; dropped once the process exited. */
  send(record: PiRecord): void {
    if (this.hasExited) return;
    this.child.stdin!.write(`${JSON.stringify(record)}\n`);
  }

  /** Hands every later event to `listener`, in the order Pi wrote them. */
  onEvent(listener: (event: PiRecord) => void): void {
    this.eventListeners.push(listener);
  }

  /** Ends the process and its group: stdin EOF first, then SIGTERM after a grace period, then SIGKILL. */
  async close(): Promise<void> {
    if (this.hasExited) {
      await this.exited;
      return;
    }
    this.isClosing = true;
    this.child.stdin!.end();
    if (await this.exitsWithin(SHUTDOWN_GRACE_MS)) return;
    this.signalGroup("SIGTERM");
    if (await this.exitsWithin(SHUTDOWN_GRACE_MS)) return;
    this.signalGroup("SIGKILL");
    await this.exited;
  }

  private receive(line: string): void {
    let record: PiRecord;
    try {
      record = JSON.parse(line) as PiRecord;
    } catch {
      console.error(`Pi process ${this.pid} wrote a line that is no JSON: ${line.slice(0, 200)}`);
      return;
    }
    const pending = record.type === "response" ? this.pendingRequests.get(String(record.id)) : undefined;
    if (pending === undefined) {
      for (const listener of this.eventListeners) listener(record);
      return;
    }
    this.startPhases.answered();
    this.pendingRequests.delete(String(record.id));
    if (record.success === false) pending.reject(new Error(`Pi refused ${record.command}: ${String(record.error)}`));
    else pending.resolve(record.data);
  }

  private finish(): void {
    this.hasExited = true;
    this.startPhases.abandon(this.isClosing ? "cancelled" : "error");
    for (const pending of this.pendingRequests.values()) pending.reject(new Error("The Pi process exited"));
    this.pendingRequests.clear();
  }

  private exitsWithin(milliseconds: number): Promise<boolean> {
    const timeout = Bun.sleep(milliseconds).then(() => false);
    return Promise.race([this.exited.then(() => true), timeout]);
  }

  private signalGroup(signal: NodeJS.Signals): void {
    if (this.child.pid === undefined) return;
    try {
      process.kill(-this.child.pid, signal);
    } catch {
      // The group is already gone.
    }
  }
}

/** The unit this process lies in, as far as the scopes it starts depend on it. */
type Starter = { unit: string; sliceGroup: string; userManagerGroup: string; isEndedWithItsGroup: boolean };

/** `null` when no scope can be started here; asked once, by the first launch. */
let starter: Starter | null | undefined;

/** The control groups of the scopes that must not outlive this process. */
const groupsEndingWithThisProcess: string[] = [];
process.on("exit", () => groupsEndingWithThisProcess.forEach(killControlGroup));

/** `launch` run in a scope of its own where this process can start one, else as it is. */
function inOwnScope(launch: PiLaunch): { launch: PiLaunch; scopeUnit: string | null } {
  if (starter === undefined) starter = findStarter(launch);
  if (starter === null) return { launch, scopeUnit: null };
  const scopeUnit = newScopeUnit();
  const sliceGroup = launch.slice === undefined ? starter.sliceGroup : namedSliceGroup(launch.slice, starter);
  if (starter.isEndedWithItsGroup) groupsEndingWithThisProcess.push(join(sliceGroup, scopeUnit));
  return { launch: scopedLaunch(launch, scopeUnit, starter), scopeUnit };
}

function findStarter({ cwd, env }: PiLaunch): Starter | null {
  const group = controlGroupOf("self");
  const userManager = `/user@${process.getuid?.()}.service`;
  const isUnderUserManager = group?.includes(`${userManager}/`) === true;
  if (!isUnderUserManager) return null;
  const userManagerGroup = group!.slice(0, group!.indexOf(userManager)) + userManager;
  const unit = basename(group!);
  const isUnit = /\.(service|scope)$/.test(unit);
  const query = ["--user", "show", "--property=KillMode", "--value", unit];
  const killMode = isUnit ? runSystemd({ command: "systemctl", args: query, cwd, env: userManagerEnv(env) }) : null;
  const isEndedWithItsGroup = KILL_MODES_ENDING_THE_GROUP.includes(killMode ?? "");
  const isSpared = KILL_MODES_SPARING_THE_GROUP.includes(killMode ?? "");
  if (isUnit && !isEndedWithItsGroup && !isSpared) return null;
  const found = { unit, sliceGroup: dirname(group!), userManagerGroup, isEndedWithItsGroup };
  const probe = scopedLaunch({ command: "true", args: [], cwd, env }, newScopeUnit(), found);
  return runSystemd(probe) === null ? null : found;
}

/** The control group of `slice`: systemd nests `a-b.slice` in `a.slice`, below the user manager's group. */
function namedSliceGroup(slice: string, { userManagerGroup }: Starter): string {
  const parts = slice.replace(/\.slice$/, "").split("-");
  const nestedSlices = parts.map((_, depth) => `${parts.slice(0, depth + 1).join("-")}.slice`);
  return join(userManagerGroup, ...nestedSlices);
}

function newScopeUnit(): string {
  return `harness-bridge-pi-${crypto.randomUUID()}.scope`;
}

function scopedLaunch(launch: PiLaunch, scopeUnit: string, { unit, isEndedWithItsGroup }: Starter): PiLaunch {
  const endedWithStarter = isEndedWithItsGroup ? [`--property=BindsTo=${unit}`] : [];
  // Without `--expand-environment=no` systemd-run rewrites `$$` and `${NAME}` in Pi's arguments.
  const slice = launch.slice === undefined ? "--slice-inherit" : `--slice=${launch.slice}`;
  const options = ["--user", "--scope", "--quiet", "--collect", slice, "--expand-environment=no"];
  options.push(`--unit=${scopeUnit}`);
  return {
    ...launch,
    command: "systemd-run",
    args: [...options, ...endedWithStarter, "--", launch.command, ...launch.args],
    env: userManagerEnv(launch.env),
  };
}

/** `env` with where systemd's tools find the user manager; a bare environment lacks it. */
function userManagerEnv(env: PiLaunch["env"]): PiLaunch["env"] {
  return { XDG_RUNTIME_DIR: `/run/user/${process.getuid?.()}`, ...env };
}

/** The trimmed stdout of a systemd tool; `null` when it fails. */
function runSystemd({ command, args, env }: PiLaunch): string | null {
  try {
    const result = Bun.spawnSync([command, ...args], { env, stderr: "inherit", timeout: SYSTEMD_TIMEOUT_MS });
    return result.success ? result.stdout.toString().trim() : null;
  } catch (error) {
    console.error(`Pi processes get no control group of their own, ${command} could not start:`, error);
    return null;
  }
}

function killControlGroup(group: string): void {
  try {
    writeFileSync(join(group, "cgroup.kill"), "1");
  } catch (error) {
    // ENOENT: the scope emptied and systemd removed it.
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
  }
}

/** The control group directory of the process `pid`; `null` without cgroup v2 or once it is gone. */
function controlGroupOf(pid: number | "self"): string | null {
  const path = readText(`/proc/${pid}/cgroup`)?.match(/^0::(\/.*)$/m)?.[1];
  return path === undefined ? null : join(CONTROL_GROUP_ROOT, path);
}

/** The number `pattern` captures in `file`; `null` when the file (a controller not enabled) or the number is missing. */
function readFigure(file: string, pattern: RegExp): number | null {
  const captured = readText(file)?.match(pattern)?.[1];
  return captured === undefined ? null : Number(captured);
}

function readText(file: string): string | null {
  try {
    return readFileSync(file, "utf8");
  } catch {
    return null;
  }
}
