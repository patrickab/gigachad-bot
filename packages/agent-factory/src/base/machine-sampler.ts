/**
 * The machine sampler: what one reading of the machine holds, the sample two successive readings make, and the start
 * of the process that takes them (`machine-sampler-runner.ts`).
 * - One sampler per factory home, under the pid lock `run-facts/machine/sampler.lock`; `startRunner` (`lock.ts`) starts
 *   it beside every runner, so nobody else has to
 * - Groups and pressure files are read through `control-group.ts` only; a figure that cannot be read is null
 * - Standing runners (this sampler, the tool server) share `STANDING_SLICE` inside the agents group: they count into its
 *   stalled share, never as work, else the sampler would run as long as the machine
 * - systemd removes an empty slice: with a user manager a missing one means that nothing runs in it, not "unknown"
 * - `lock.ts` imports this module and is imported by it: nothing of either may run while the modules load
 */
import { appendFile, readdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import type { MachineSample } from "../answers.ts";
import {
  AGENTS_SLICE,
  HEAVY_SLICE,
  STANDING_SLICE,
  isUserManagerReachable,
  readGroupStalled,
  readMachineStalled,
  readMemoryAvailableBytes,
  sliceControlGroup,
  stalledShare,
  unitsInGroup,
  type StalledTime,
} from "./control-group.ts";
import { lockFile, lockHeld, procStart, startRunner } from "./lock.ts";
import { factoryHome } from "./settings.ts";
import { errorText, isBusy } from "./util.ts";

const SAMPLE_INTERVAL_MS = 10_000;
/** How long nothing of the factory must have run before the sampler ends. */
const IDLE_END_MS = 5 * 60_000;
const MICROSECONDS_PER_MS = 1000;
const RUNNER_PATH = join(import.meta.dirname, "machine-sampler-runner.ts");

/** Set to `off`, no sampler starts: a test's runners must not leave one behind (`test-preload.ts`). */
export const SAMPLER_ENV = "FACTORY_MACHINE_SAMPLER";

/** What a sampler watches and how often; a test watches folders of its own. */
export type SamplerWatch = { heavyGroup: string; agentsGroup: string; intervalMs: number; idleEndMs: number };

/** The machine at one moment; stalled and CPU times are totals that only grow. */
export type MachineReading = {
  at: string;
  /** Monotonic, for the length of an interval: the wall clock can be set. */
  clockMs: number;
  machine: StalledTime;
  memoryAvailableBytes: number | null;
  /** Null without a user manager, where no heavy group can exist. */
  heavy: { cpuStalledMs: number | null; commands: number } | null;
  agents: { cpuStalledMs: number | null; running: number };
  /** CPU time of this process since it started. */
  recorderCpuMs: number;
  /** Whether a runner that is not a standing one, a heavy command or an agent runs. */
  isFactoryWorking: boolean;
};

const machineDir = () => join(factoryHome(), "run-facts", "machine");
export const samplerLock = () => join(machineDir(), "sampler.lock");
/** One file per measured agent launch, named after its session, holding the pid of the process that measures it. */
const runningDir = () => join(machineDir(), "running");

/** The markers of running agents whose measuring process lives; a crashed one leaves its marker behind. */
async function countRunningAgents(): Promise<number> {
  const markers = await readdir(runningDir()).catch(() => []);
  const processStarts = await Promise.all(
    markers.map(async (session) => {
      const pid = await readFile(join(runningDir(), session), "utf8").catch(() => "");
      return procStart(Number(pid));
    }),
  );
  return processStarts.filter((start) => start !== null).length;
}

export async function readMachine({ heavyGroup, agentsGroup }: SamplerWatch): Promise<MachineReading> {
  const heavyCommands = unitsInGroup(heavyGroup) ?? ((await isUserManagerReachable()) ? [] : null);
  const workingRunners = (unitsInGroup(agentsGroup) ?? []).filter((unit) => unit !== STANDING_SLICE);
  const runningAgents = await countRunningAgents();
  const cpu = process.cpuUsage();
  return {
    at: new Date().toISOString(),
    clockMs: performance.now(),
    machine: readMachineStalled(),
    memoryAvailableBytes: readMemoryAvailableBytes(),
    heavy: heavyCommands && { cpuStalledMs: readGroupStalled(heavyGroup).cpuStalledMs, commands: heavyCommands.length },
    agents: { cpuStalledMs: readGroupStalled(agentsGroup).cpuStalledMs, running: runningAgents },
    recorderCpuMs: Math.round((cpu.user + cpu.system) / MICROSECONDS_PER_MS),
    isFactoryWorking: workingRunners.length > 0 || (heavyCommands ?? []).length > 0 || runningAgents > 0,
  };
}

/** The sample of `reading`, its shares over the time since `previous`; the first sample's CPU time is that of the sampler's start. */
export function sampleOf(previous: MachineReading | null, reading: MachineReading): Omit<MachineSample, "machine"> {
  const intervalMs = previous === null ? 0 : reading.clockMs - previous.clockMs;
  const shareSince = (first: number | null | undefined, last: number | null) => stalledShare(first ?? null, last, intervalMs);
  const { machine, heavy, agents } = reading;
  return {
    at: reading.at,
    cpuStalledShare: shareSince(previous?.machine.cpuStalledMs, machine.cpuStalledMs),
    memoryStalledShare: shareSince(previous?.machine.memoryStalledMs, machine.memoryStalledMs),
    memoryAvailableBytes: reading.memoryAvailableBytes,
    heavy: heavy && { cpuStalledShare: shareSince(previous?.heavy?.cpuStalledMs, heavy.cpuStalledMs), commands: heavy.commands },
    agents: { cpuStalledShare: shareSince(previous?.agents.cpuStalledMs, agents.cpuStalledMs), running: agents.running },
    recorderCpuMs: reading.recorderCpuMs - (previous?.recorderCpuMs ?? 0),
  };
}

function factoryWatch(): SamplerWatch {
  return {
    heavyGroup: sliceControlGroup(HEAVY_SLICE),
    agentsGroup: sliceControlGroup(AGENTS_SLICE),
    intervalMs: SAMPLE_INTERVAL_MS,
    idleEndMs: IDLE_END_MS,
  };
}

/**
 * Starts the sampler unless one runs. Never throws: a failed start goes to `sampler.log` and the next runner tries again.
 * `startRunner` calls this for the sampler too; the lock, held by then, ends that second call.
 */
export async function startMachineSampler(watch: SamplerWatch = factoryWatch()): Promise<void> {
  if (process.env[SAMPLER_ENV] === "off") return;
  const lock = samplerLock();
  const log = join(machineDir(), "sampler.log");
  try {
    if (await lockHeld(lock)) return;
    await lockFile(lock, "a machine sampler runs");
    await startRunner({ lock, argv: [RUNNER_PATH, JSON.stringify(watch)], env: process.env, log, cwd: machineDir(), isStanding: true });
  } catch (error) {
    if (isBusy(error)) return;
    await appendFile(log, `${new Date().toISOString()} start: ${errorText(error)}\n`).catch(() => {});
  }
}
