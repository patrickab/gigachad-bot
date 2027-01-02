// Runs one Pi process in RPC mode: sends it commands, hands on its events and ends it with everything it started.
// Where the user's service manager allows it, the process gets a control group of its own that counts its usage.
import { spawn, type ChildProcess } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";

import type { ResourceUsage, SessionId } from "harness-bridge";
import { currentTrace, record, type Outcome } from "perf";

import type { PiLaunch } from "./launch";
import { LineSplitter } from "./wire/protocol";

/** An event, or a command and its response. */
export type PiRecord = { type: string; [field: string]: unknown };

const SHUTDOWN_GRACE_MS = 1000;
const STDOUT_DRAIN_MS = 500;
const SYSTEMD_TIMEOUT_MS = 5000;
// A scope leaves the starter's unit, whose limits and end then miss it: the unit's `KillMode` says what its end does.
const KILL_MODES_ENDING_THE_GROUP = ["control-group", "mixed"];
const KILL_MODES_SPARING_THE_GROUP = ["process", "none"];
const CONTROL_GROUP_ROOT = "/sys/fs/cgroup";
const MICROSECONDS_PER_MS = 1000;

type PendingRequest = { resolve(data: unknown): void; reject(error: Error): void };

/** Pi answered a command with a refusal: it definitely did not carry it out. */
export class PiRefusal extends Error {}

/** Times how long a session's process takes to run, then to answer its first command. */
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
  /** Resolves once the process is gone and its records were handed on; `null`: a signal ended it. */
  readonly exited: Promise<number | null>;
  private readonly child: ChildProcess;
  private readonly pendingRequests = new Map<string, PendingRequest>();
  private readonly eventListeners: ((event: PiRecord) => void)[] = [];
  private nextRequestId = 1;
  private hasExited = false;
  private isClosing = false;
  private readonly startPhases: StartPhases;
  private readonly startedAt = new Date().toISOString();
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
        // A killed bwrap leaves its Pi running in the group, writing a session held to be closed.
        if (signal !== null) this.signalGroup("SIGKILL");
        // `exit` can come before stdout is read, and a grandchild may hold stdout open for good.
        await Promise.race([stdoutClosed, Bun.sleep(STDOUT_DRAIN_MS)]);
        stdout.destroy();
        this.finish();
        resolve(code);
      });
    });
  }

  /** `session` is named in the process's performance records; without one it records none. */
  static start(launch: PiLaunch, session?: SessionId): PiProcess {
    return new PiProcess(launch, session);
  }

  get pid(): number | undefined {
    return this.child.pid;
  }

  get isRunning(): boolean {
    return !this.hasExited;
  }

  /** Covers all the process started; `null` once it exited, `null` figures without a control group. */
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

  /** `null` without one, also before `systemd-run` moved the process there. */
  private ownControlGroup(): string | null {
    const group = controlGroupOf(this.child.pid ?? "self");
    const isOwnScope = group !== null && basename(group) === this.scopeUnit;
    return isOwnScope ? group : null;
  }

  /** Answers the response's `data`; rejects when Pi refuses the command or the process exits. */
  request<Data = unknown>(command: PiRecord): Promise<Data> {
    if (this.hasExited) return Promise.reject(new Error(`The Pi process has exited; ${command.type} was not sent`));
    const id = `harness-bridge-${this.nextRequestId++}`;
    return new Promise((resolve, reject) => {
      this.pendingRequests.set(id, { resolve: resolve as (data: unknown) => void, reject });
      this.child.stdin!.write(`${JSON.stringify({ ...command, id })}\n`);
    });
  }

  /** For records Pi does not answer; dropped once the process exited. */
  send(record: PiRecord): void {
    if (this.hasExited) return;
    this.child.stdin!.write(`${JSON.stringify(record)}\n`);
  }

  onEvent(listener: (event: PiRecord) => void): void {
    this.eventListeners.push(listener);
  }

  /** Asks Pi to shut down, then signals its whole process group. */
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
    if (record.success === false) pending.reject(new PiRefusal(`Pi refused ${record.command}: ${String(record.error)}`));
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
    if (this.child.pid !== undefined) signalProcessGroup(this.child.pid, signal);
  }
}

/** A group already gone is ignored; any other failure is only logged. */
export function signalProcessGroup(pid: number, signal: NodeJS.Signals): void {
  try {
    process.kill(-pid, signal);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ESRCH") return;
    console.error(`Process group ${pid} could not be sent ${signal}:`, error);
  }
}

/** The unit this process lies in. */
type Starter = { unit: string; sliceGroup: string; userManagerGroup: string; isEndedWithItsGroup: boolean };

/** `null`: no scope can be started here. `undefined`: not asked yet. */
let starter: Starter | null | undefined;

// `BindsTo` covers a stop or crash of the unit, but a restart reaches no scope.
const groupsEndingWithThisProcess: string[] = [];
process.on("exit", () => groupsEndingWithThisProcess.forEach(killControlGroup));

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

// systemd nests `a-b.slice` in `a.slice`, below the user manager's group.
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
  // `--scope` execs the command, so pid and process group stay the child's.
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

// A bare environment lacks where systemd's tools find the user manager.
function userManagerEnv(env: PiLaunch["env"]): PiLaunch["env"] {
  return { XDG_RUNTIME_DIR: `/run/user/${process.getuid?.()}`, ...env };
}

/** The trimmed stdout; `null` when the command fails. */
function runSystemd({ command, args, env }: PiLaunch): string | null {
  try {
    const result = Bun.spawnSync([command, ...args], { env, stderr: "inherit", timeout: SYSTEMD_TIMEOUT_MS });
    return result.success ? result.stdout.toString().trim() : null;
  } catch (error) {
    console.error(`Pi processes get no control group of their own, ${command} could not start:`, error);
    return null;
  }
}

/** A group already gone is ignored; any other failure is only logged. */
function killControlGroup(group: string): void {
  try {
    writeFileSync(join(group, "cgroup.kill"), "1");
  } catch (error) {
    // ENOENT: the scope emptied and systemd removed it.
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return;
    console.error(`Control group ${group} could not be killed:`, error);
  }
}

/** `null` without cgroup v2 or once the process is gone. */
function controlGroupOf(pid: number | "self"): string | null {
  const path = readText(`/proc/${pid}/cgroup`)?.match(/^0::(\/.*)$/m)?.[1];
  return path === undefined ? null : join(CONTROL_GROUP_ROOT, path);
}

/** `null` when the file (its controller not enabled) or the number is missing. */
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
