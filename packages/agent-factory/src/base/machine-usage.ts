/**
 * `runMeasured`, the one way to run a heavy command: the result of `runCommand`, and one `command` fact of what it cost.
 * - It runs in a transient scope of its own in `HEAVY_SLICE`. `systemd-run --scope` and the wrapper shell both exec, so
 *   the spawned pid is the command itself: exit code, signals and process group are those of a plain run
 * - A group is gone with its last process: a holder process keeps it until its figures are read. The holder ends by
 *   itself when the caller dies
 * - What the command left running, such as a watcher that cleans up after it, gets `LEFTOVER_GRACE_MS` to end, then the
 *   kernel kills it. That time is in neither the figures nor the fact's `endedAt`
 * - The user manager is found with `XDG_RUNTIME_DIR` unset or empty too (`userRuntimeDirectory`). `systemd-run` needs the
 *   variable: it gets it, the command sees it as the caller had it
 * - No scope (no user manager, or `systemd-run` failed before the wrapper left its mark): the command runs plainly, every
 *   figure null, `limited` false, and what it leaves behind stays
 * - Work the command hands to a service manager or container daemon runs outside its group, unseen
 * - What readers of the facts share with it: the name a command is recorded under (`commandName`) and the cores a
 *   recorded one used (`coresUsed`)
 * - A command given a `testReport` file finds its path in `FACTORY_TEST_REPORT` and may name the tests it ran there,
 *   one `passed<TAB><name>` or `failed<TAB><name>` per line (contract test-runs); they go into its fact
 * - Callers do not call it inside a measured command (`FACTORY_SLOT_HELD`)
 */
import { randomUUID } from "node:crypto";
import { existsSync, rmSync, writeFileSync } from "node:fs";
import { readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { CommandFact, CommandUse, CoreBooking, MachineUsage, UsageSubject } from "../answers.ts";
import { AGENT_VALUE } from "./agent-values.ts";
import { countProcesses, HEAVY_SLICE, isUserManagerReachable, readCpuWeight, readGroupUsage, sliceControlGroup, unitsInGroup, userRuntimeDirectory } from "./control-group.ts";
import { launchedSubject, recordRunFact } from "./run-facts.ts";
import { runCommand, type CommandOptions, type CommandResult, type Exec } from "./run.ts";
import { holdFactoryCpuWeight, onPath } from "./spawn.ts";

export type MeasuredOptions = CommandOptions & {
  use: CommandUse | null;
  /** The name to group runs by; default: the command's first words. */
  command?: string;
  /** The most cores the command and all it starts may use together. */
  cores?: number;
  booking?: CoreBooking;
  /** Default: the factory agent whose session the calling process runs in. */
  subject?: UsageSubject;
  /** Runs the command, for example a `CommandRunner`'s cancellable `run`; one that ignores `spawnAs` stays unmeasured. */
  exec?: Exec;
  /** A file that does not exist yet, for the command to name its tests in; removed once read. */
  testReport?: string;
  /** Called with the command's fact once it is recorded. */
  onRecorded?: (fact: RecordedCommand) => void;
};

export type RecordedCommand = Omit<CommandFact, "machine">;

/** `limited`: the kernel held the command to its `cores`; true for a measured one without `cores`. */
type Measurement = { usage: MachineUsage; limited: boolean };
export type MeasuredResult = CommandResult & Measurement;

const UNMEASURED: Measurement = {
  usage: { cpuUserMs: null, cpuSystemMs: null, cpuStalledMs: null, memoryPeakBytes: null, pidsPeak: null },
  limited: false,
};
const NO_SUBJECT: UsageSubject = { wave: null, plan: null, task: null, agent: null };
const COMMAND_NAME_WORDS = 2;
const ENV_ASSIGNMENT = /^[A-Za-z_]\w*=/;
/** How long what a command left running may go on: enough for the clean-up of `test-preload.ts` and `factory/gates.sh`. */
const LEFTOVER_GRACE_MS = 5000;
/** How long the end of a killed group is waited for; only a process stuck in the kernel takes longer. */
const UNIT_END_WAIT_MS = 5000;
const UNIT_POLL_MS = 5;
const TEST_REPORT_ENV = "FACTORY_TEST_REPORT";
const TEST_REPORT_LINE = /^(passed|failed)\t(.+)$/;

/**
 * Arguments: the mark, whose file name is the unit's, the caller's pid, the command.
 * - The holder is no child of the command (double fork) and no member of its process group (`setsid`)
 * - It starts only inside the unit, where `endUnit` finds it: a stand-in `systemd-run` may start no unit
 */
const WRAPPER_SCRIPT = `: > "$1"
read -r group </proc/self/cgroup
case "$group" in */"\${1##*/}") (setsid tail --pid="$2" -f /dev/null </dev/null >/dev/null 2>&1 &) ;; esac
shift 2
exec "$@"`;

export async function runMeasured(argv: string[], options: MeasuredOptions): Promise<MeasuredResult> {
  const { use, command, cores, booking, subject, exec = runCommand, testReport, onRecorded, ...commandOptions } = options;
  if (testReport !== undefined) commandOptions.env = { ...commandOptions.env, [TEST_REPORT_ENV]: testReport };
  const runtimeDirectory = userRuntimeDirectory({ ...process.env, ...commandOptions.env });
  const isScopePossible = canStart(argv, commandOptions) && (await isUserManagerReachable(runtimeDirectory));
  const systemdRun = isScopePossible ? onPath("systemd-run") : null;

  const startedAt = new Date().toISOString();
  let endedAt = startedAt;
  let exit: number | null = null;
  let measurement = UNMEASURED;
  const timedExec: Exec = async (...call) => {
    try {
      return await exec(...call);
    } finally {
      endedAt = new Date().toISOString();
    }
  };
  try {
    const run = systemdRun === null ? null : await runInScope(argv, commandOptions, timedExec, systemdRun, cores);
    const result = run?.result ?? (await timedExec(argv, commandOptions));
    exit = result.exitCode;
    measurement = run?.measurement ?? UNMEASURED;
    return { ...result, ...measurement };
  } finally {
    const tests = testReport === undefined ? undefined : await takeTestReport(testReport);
    const fact: RecordedCommand = {
      ...(subject ?? (await callingAgent())),
      use,
      command: command ?? commandName(argv),
      booking: booking ?? null,
      startedAt,
      endedAt,
      exit,
      ...measurement,
      ...(tests && { tests }),
    };
    await recordRunFact({ fact: "command", ...fact });
    onRecorded?.(fact);
  }
}

/** The tests the command named in the report file at `path`, which is removed; undefined when it named none. */
async function takeTestReport(path: string): Promise<CommandFact["tests"]> {
  try {
    const lines = (await readFile(path, "utf8")).split("\n");
    const tests = lines.flatMap((reportLine) => {
      const match = TEST_REPORT_LINE.exec(reportLine);
      return match === null ? [] : [{ name: match[2], outcome: match[1] as "passed" | "failed" }];
    });
    await rm(path);
    return tests.length > 0 ? tests : undefined;
  } catch {
    // No report, or one that cannot be read: it never changes the command's result.
    await rm(path, { recursive: true, force: true });
    return undefined;
  }
}

/**
 * The name a command without a `command` of its own is recorded under: its first words.
 * Those after every leading `env NAME=value ...`, whose values can differ on every run.
 */
export function commandName(argv: readonly string[]): string {
  if (argv[0] !== "env") return argv.slice(0, COMMAND_NAME_WORDS).join(" ");
  const commandStart = argv.findIndex((word, index) => index > 0 && !ENV_ASSIGNMENT.test(word));
  return commandStart === -1 ? "env" : commandName(argv.slice(commandStart));
}

/** The cores a recorded command used on average, its CPU time over its run time; null when it was not measured. */
export function coresUsed({ usage, startedAt, endedAt }: Pick<CommandFact, "usage" | "startedAt" | "endedAt">): number | null {
  const runMs = Date.parse(endedAt) - Date.parse(startedAt);
  if (usage.cpuUserMs === null || usage.cpuSystemMs === null || runMs <= 0) return null;
  return (usage.cpuUserMs + usage.cpuSystemMs) / runMs;
}

/** Whether the command can be found; one that cannot fails plainly, with the error `runCommand` gives. */
function canStart(argv: string[], { cwd, env }: CommandOptions): boolean {
  const path = env?.PATH ?? process.env.PATH ?? "";
  return existsSync(cwd) && Bun.which(argv[0], { PATH: path, cwd }) !== null;
}

/** Whom the factory agent works for whose session the calling process runs in. */
async function callingAgent(): Promise<UsageSubject> {
  const session = process.env[AGENT_VALUE.sessionId];
  if (!session) return NO_SUBJECT;
  try {
    return (await launchedSubject(session)) ?? NO_SUBJECT;
  } catch {
    // Facts that cannot be read never change a command's result: its subject is unknown.
    return NO_SUBJECT;
  }
}

/** Runs the command in a scope of its own; null when the scope could not be started and nothing ran. */
async function runInScope(argv: string[], options: CommandOptions, exec: Exec, systemdRun: string, cores: number | undefined): Promise<{ result: CommandResult; measurement: Measurement } | null> {
  const unit = `factory-command-${randomUUID()}.scope`;
  const startedMark = join(tmpdir(), unit);
  let isScopeAsked = false;
  const commandEnvironment = { ...process.env, ...options.env };
  const runtimeDirectory = userRuntimeDirectory(commandEnvironment);
  const isRuntimeDirectoryAdded = !commandEnvironment.XDG_RUNTIME_DIR;
  const restoreRuntimeDirectory = commandEnvironment.XDG_RUNTIME_DIR === undefined ? "unset XDG_RUNTIME_DIR" : "XDG_RUNTIME_DIR=";
  const wrapperScript = isRuntimeDirectoryAdded ? `${restoreRuntimeDirectory}\n${WRAPPER_SCRIPT}` : WRAPPER_SCRIPT;
  const spawnAs = (command: string[]) => {
    isScopeAsked = true;
    const scope = ["/usr/bin/env", `XDG_RUNTIME_DIR=${runtimeDirectory}`, ...scopeArguments(systemdRun, unit, cores)];
    return [...scope, "/bin/sh", "-c", wrapperScript, "sh", startedMark, String(process.pid), ...command];
  };
  holdFactoryCpuWeight({ ...commandEnvironment, XDG_RUNTIME_DIR: runtimeDirectory });
  let measurement = UNMEASURED;
  try {
    const result = await exec(argv, { ...options, spawnAs });
    const hasFailedToStart = isScopeAsked && !result.killed && !existsSync(startedMark);
    if (hasFailedToStart) return null;
    measurement = measure(unit, cores);
    return { result, measurement };
  } finally {
    await endUnit(unit);
    rmSync(startedMark, { force: true });
  }
}

function scopeArguments(systemdRun: string, unit: string, cores: number | undefined): string[] {
  const properties = [
    "MemoryAccounting=yes",
    "TasksAccounting=yes",
    // As in a plain run, one process killed for memory does not end the others.
    "OOMPolicy=continue",
    ...(cores === undefined ? [] : [`CPUQuota=${Math.round(cores * 100)}%`]),
  ];
  return [
    ...[systemdRun, "--user", "--scope", "--quiet", "--collect", "--expand-environment=no"],
    ...[`--unit=${unit}`, `--slice=${HEAVY_SLICE}`],
    ...properties.map((property) => `--property=${property}`),
    "--",
  ];
}

function isUnitRunning(unit: string): boolean {
  return unitsInGroup(sliceControlGroup(HEAVY_SLICE))?.includes(unit) ?? false;
}

/** The figures of the unit, whose holder still runs. */
function measure(unit: string, cores: number | undefined): Measurement {
  if (!isUnitRunning(unit)) return UNMEASURED;
  const group = join(sliceControlGroup(HEAVY_SLICE), unit);
  const usage = readGroupUsage(group);
  const processesPeak = usage.pidsPeak === null ? null : usage.pidsPeak - 1; // without the holder
  // Only a group with the kernel's CPU controller has a weight, and only there the quota holds.
  const isLimited = cores === undefined || readCpuWeight(group) !== null;
  return { usage: { ...usage, pidsPeak: processesPeak }, limited: isLimited };
}

/** Lets what the command left running end by itself for a while, then kills the rest and waits until systemd removed the unit. */
async function endUnit(unit: string): Promise<void> {
  if (!isUnitRunning(unit)) return;
  const group = join(sliceControlGroup(HEAVY_SLICE), unit);
  const hasLeftovers = () => (countProcesses(group) ?? 0) > 1; // more than the holder
  await waitWhile(hasLeftovers, LEFTOVER_GRACE_MS);
  try {
    writeFileSync(join(group, "cgroup.kill"), "1");
  } catch {
    // it ended meanwhile
  }
  await waitWhile(() => isUnitRunning(unit), UNIT_END_WAIT_MS);
}

async function waitWhile(isPending: () => boolean, limitMs: number): Promise<void> {
  const deadline = Date.now() + limitMs;
  while (isPending() && Date.now() < deadline) await Bun.sleep(UNIT_POLL_MS);
}
