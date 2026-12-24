/** The machine sampler: the arithmetic of a sample, what a reading counts, and the life of its process. */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { until } from "../task/core-test-kit.ts";
import { STANDING_SLICE } from "./control-group.ts";
import { lockRunner, procStart } from "./lock.ts";
import { readMachine, SAMPLER_ENV, samplerLock, sampleOf, startMachineSampler, type MachineReading, type SamplerWatch } from "./machine-sampler.ts";
import { readRunFacts } from "./run-facts.ts";
import { factoryHome } from "./settings.ts";

const FIRST: MachineReading = {
  at: "2026-12-24T12:00:00.000Z",
  clockMs: 1_000,
  machine: { cpuStalledMs: 50_000, memoryStalledMs: 400 },
  memoryAvailableBytes: 8_000,
  heavy: { cpuStalledMs: 700, commands: 1 },
  agents: { cpuStalledMs: 900, running: 2 },
  recorderCpuMs: 80,
  isFactoryWorking: true,
};
const SECOND: MachineReading = {
  at: "2026-12-24T12:00:10.000Z",
  clockMs: 11_000,
  machine: { cpuStalledMs: 55_000, memoryStalledMs: 400 },
  memoryAvailableBytes: 7_000,
  heavy: { cpuStalledMs: 3_200, commands: 3 },
  agents: { cpuStalledMs: 1_900, running: 4 },
  recorderCpuMs: 83,
  isFactoryWorking: true,
};

describe("sampleOf", () => {
  test("shares are the growth of stalled time over the interval, the recorder's CPU time that since the last sample", () => {
    expect(sampleOf(FIRST, SECOND)).toEqual({
      at: SECOND.at,
      cpuStalledShare: 0.5,
      memoryStalledShare: 0,
      memoryAvailableBytes: 7_000,
      heavy: { cpuStalledShare: 0.25, commands: 3 },
      agents: { cpuStalledShare: 0.1, running: 4 },
      recorderCpuMs: 3,
    });
  });

  test("a first reading has no shares", () => {
    expect(sampleOf(null, FIRST)).toEqual({
      at: FIRST.at,
      cpuStalledShare: null,
      memoryStalledShare: null,
      memoryAvailableBytes: 8_000,
      heavy: { cpuStalledShare: null, commands: 1 },
      agents: { cpuStalledShare: null, running: 2 },
      recorderCpuMs: 80,
    });
  });

  test("a share never exceeds 1", () => {
    const stalledThroughout = { ...SECOND, machine: { cpuStalledMs: 60_020, memoryStalledMs: 400 } };
    expect(sampleOf(FIRST, stalledThroughout).cpuStalledShare).toBe(1);
  });

  test("without a heavy group heavy is null, an unreadable figure only itself", () => {
    const partlyUnknown = { ...SECOND, machine: { cpuStalledMs: null, memoryStalledMs: 1_400 }, memoryAvailableBytes: null, heavy: null, agents: { cpuStalledMs: null, running: 4 } };
    expect(sampleOf(FIRST, partlyUnknown)).toMatchObject({
      cpuStalledShare: null,
      memoryStalledShare: 0.1,
      memoryAvailableBytes: null,
      heavy: null,
      agents: { cpuStalledShare: null, running: 4 },
    });
  });

  test("a group that began since the last reading has no share yet", () => {
    expect(sampleOf({ ...FIRST, heavy: null }, SECOND).heavy).toEqual({ cpuStalledShare: null, commands: 3 });
  });
});

describe("on a factory home of its own", () => {
  const savedAgentDir = process.env.PI_CODING_AGENT_DIR;
  const savedRuntimeDir = process.env.XDG_RUNTIME_DIR;
  /** Above the largest pid Linux gives (2^22). */
  const DEAD_PID = 4_194_305;
  let dir: string;
  let watch: SamplerWatch;

  function addUnit(group: string, unit: string): void {
    mkdirSync(join(group, unit), { recursive: true });
    writeFileSync(join(group, "cpu.pressure"), "some avg10=0.00 avg60=0.00 avg300=0.00 total=5000\n");
  }

  function markRunning(session: string, pid: number): void {
    const running = join(factoryHome(), "run-facts", "machine", "running");
    mkdirSync(running, { recursive: true });
    writeFileSync(join(running, session), String(pid));
  }

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), "factory-sampler-"));
    process.env.PI_CODING_AGENT_DIR = join(dir, "agent");
    // No user manager answers in it.
    process.env.XDG_RUNTIME_DIR = dir;
    watch = { heavyGroup: join(dir, "heavy"), agentsGroup: join(dir, "agents"), intervalMs: 50, idleEndMs: 200 };
  });
  afterEach(() => {
    process.env.PI_CODING_AGENT_DIR = savedAgentDir;
    if (savedRuntimeDir === undefined) delete process.env.XDG_RUNTIME_DIR;
    else process.env.XDG_RUNTIME_DIR = savedRuntimeDir;
    process.env[SAMPLER_ENV] = "off";
    rmSync(dir, { recursive: true, force: true });
  });

  test("a reading counts heavy commands and the agents whose measuring process lives", async () => {
    addUnit(watch.heavyGroup, "gate.scope");
    addUnit(watch.agentsGroup, "runner.scope");
    markRunning("living", process.pid);
    markRunning("crashed", DEAD_PID);
    expect(await readMachine(watch)).toMatchObject({ heavy: { cpuStalledMs: 5, commands: 1 }, agents: { cpuStalledMs: 5, running: 1 }, isFactoryWorking: true });
  });

  test.each<[string, () => void, boolean]>([
    ["standing runners alone", () => {}, false],
    ["a working runner beside them", () => addUnit(watch.agentsGroup, "runner.scope"), true],
    ["a heavy command beside them", () => addUnit(watch.heavyGroup, "gate.scope"), true],
    ["a live agent marker beside them", () => markRunning("living", process.pid), true],
  ])("whether the factory works: %s", async (_name, addWork, isFactoryWorking) => {
    addUnit(watch.agentsGroup, join(STANDING_SLICE, "tool-server.scope"));
    addWork();
    expect(await readMachine(watch)).toMatchObject({ agents: { cpuStalledMs: 5 }, isFactoryWorking });
  });

  test("without a user manager heavy is null, the living agents are still counted", async () => {
    markRunning("living", process.pid);
    expect(await readMachine(watch)).toMatchObject({ heavy: null, agents: { cpuStalledMs: null, running: 1 }, isFactoryWorking: true });
  });

  test("with a user manager a missing slice means nothing runs in it", async () => {
    markRunning("crashed", DEAD_PID);
    mkdirSync(join(dir, "systemd"));
    const userManager = createServer().listen(join(dir, "systemd", "private"));
    try {
      const nothingRuns = { heavy: { cpuStalledMs: null, commands: 0 }, agents: { cpuStalledMs: null, running: 0 }, isFactoryWorking: false };
      const reading = await readMachine(watch);
      expect(reading).toMatchObject(nothingRuns);
      expect(sampleOf(FIRST, reading).heavy).toEqual({ cpuStalledShare: null, commands: 0 });
    } finally {
      userManager.close();
    }
  });

  /** The processes that carry this test's folder in their command line. */
  function samplerPids(): number[] {
    return Bun.spawnSync(["pgrep", "-f", watch.agentsGroup]).stdout.toString().split("\n").filter(Boolean).map(Number);
  }
  const samples = async () => (await readRunFacts("all", { samples: { from: "2000-01-01T00:00:00Z", to: "2100-01-01T00:00:00Z" } })).machineSamples;

  test("one process samples however often it is started, and ends once nothing runs", async () => {
    delete process.env[SAMPLER_ENV];
    addUnit(watch.agentsGroup, "runner.scope");
    await startMachineSampler(watch);
    const pid = Number(readFileSync(samplerLock(), "utf8").split(" ")[0]);
    await until(async () => (await samples()).length >= 2);

    await startMachineSampler(watch);
    expect(samplerPids()).toEqual([pid]);
    expect(await lockRunner(samplerLock(), JSON.stringify(watch))).toBe(pid);

    rmSync(join(watch.agentsGroup, "runner.scope"), { recursive: true });
    await until(async () => (await procStart(pid)) === null);
    expect(samplerPids()).toEqual([]);
    expect(await lockRunner(samplerLock(), JSON.stringify(watch))).toBeNull();
    const recorded = await samples();
    expect(recorded.every((sample) => typeof sample.recorderCpuMs === "number")).toBe(true);
    expect(recorded.at(-1)).toMatchObject({ heavy: null, agents: { cpuStalledShare: 0, running: 0 } });
  });
});
