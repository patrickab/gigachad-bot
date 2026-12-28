/** The `machine` insights section (`insights-machine.ts`) over hand-built run facts of two machines: each figure hand-computed, unknown stays null. */
import { describe, expect, test } from "bun:test";
import type { AgentType, CommandFact, MachineInsight, MachineSample, MachineUsage } from "../answers.ts";
import type { AgentReading, LaunchFact, RunFacts } from "../base/run-facts.ts";
import type { InsightWave } from "./insights.ts";
import { machineInsightOf } from "./insights-machine.ts";

// Two hours: a pressure span is one minute long.
const WINDOW = { from: "2025-01-01T10:00:00.000Z", to: "2025-01-01T12:00:00.000Z" };
const BEFORE = "2025-01-01T09:59:59.999Z";
const UNKNOWN: MachineUsage = { cpuUserMs: null, cpuSystemMs: null, cpuStalledMs: null, memoryPeakBytes: null, pidsPeak: null };

/** `minutes` after the window's start. */
const at = (minutes: number) => new Date(Date.parse(WINDOW.from) + minutes * 60_000).toISOString();
const usage = (figures: Partial<MachineUsage>): MachineUsage => ({ ...UNKNOWN, ...figures });

const WAVE: InsightWave = {
  id: "wave-a", tag: "tag/a", plan: "", began: WINDOW.from, ended: null, titles: {}, specifications: [], mergedAt: null, queued: { ms: 0, since: null }, mergeHold: { ms: 0, since: null }, reviews: [], rests: { phases: [], questions: [], isAtRest: true },
  table: { wave: "wave-a", tag: "tag/a", plan: "", at: WINDOW.to, rows: [], byRole: {}, flow: { coders: null, longestChain: null, idleMs: 0 }, estimated: "" },
  runs: [{ id: "coder:t1", type: "coder", task: "t1", started: WINDOW.from, time: null, usage: null }, { id: "scout:s1", type: "scout", task: "t1", started: WINDOW.from, time: null, usage: null }],
  tasks: [{ key: "store", id: "t1", state: "done", time: null }],
};

/** A command that ran for one minute until `endedAt`. */
function command(fact: Partial<CommandFact>): CommandFact {
  const endedAt = fact.endedAt ?? at(10);
  const startedAt = new Date(Date.parse(endedAt) - 60_000).toISOString();
  return { machine: "alpha", wave: null, plan: null, task: null, agent: null, use: "check", command: "types", booking: null, startedAt, endedAt, exit: 0, limited: true, usage: UNKNOWN, ...fact };
}

function launch(role: AgentType, id: string, fact: Partial<LaunchFact> = {}): LaunchFact {
  const chars = { systemPrompt: 0, brief: 0, map: 0, contracts: 0, other: 0 };
  return { at: at(1), agent: `${role}:${id}`, role, wave: "wave-a", plan: null, model: null, provider: null, chars, session: id, tier: null, thinking: null, release: null, parts: [], prices: null, machine: "alpha", usage: null, ...fact };
}

function sample(fact: Partial<MachineSample>): MachineSample {
  return { at: at(0), machine: "alpha", cpuStalledShare: null, memoryStalledShare: null, memoryAvailableBytes: null, heavy: null, agents: null, ...fact };
}

const reading = (session: string, readAt: string): AgentReading => ({ at: readAt, session, machine: "alpha", usage: UNKNOWN });

function machinesOf(facts: Partial<RunFacts>): MachineInsight[] {
  const all: RunFacts = { coveredWaves: [], launches: [], spans: [], gates: [], providerEvents: [], specInputs: [], merges: [], waves: [], contextChanges: [], orchestratorTurns: [], handOvers: [], commands: [], agentReadings: [], machineSamples: [], ...facts };
  return machineInsightOf([WAVE], all, WINDOW).machines;
}

describe("commands", () => {
  const booking = (waitMs: number) => ({ cores: 2, askedAt: at(0), gotAt: new Date(Date.parse(at(0)) + waitMs).toISOString() });

  test("are grouped per machine by use and name, with sums, peaks and spreads, most CPU time first", () => {
    const machines = machinesOf({
      commands: [
        command({ usage: usage({ cpuUserMs: 50_000, cpuSystemMs: 10_000, cpuStalledMs: 5, memoryPeakBytes: 300, pidsPeak: 4 }), booking: booking(1000) }),
        command({ usage: usage({ cpuUserMs: 100_000, cpuSystemMs: 20_000, memoryPeakBytes: 200, pidsPeak: 9 }), booking: booking(3000) }),
        command({ use: "suite", usage: usage({ cpuUserMs: 200_000 }) }),
        command({ machine: "beta", usage: usage({ cpuUserMs: 7 }) }),
      ],
    });
    expect(machines.map((machine) => machine.machine)).toEqual(["alpha", "beta"]);
    const [suite, check] = machines[0]!.commands;
    expect(suite).toMatchObject({ use: "suite", command: "types", runs: 1, cpuUserMs: 200_000, cpuSystemMs: null, coresUsed: { median: null, p95: null }, coreWaitMs: { median: null, p95: null } });
    expect(check).toMatchObject({ use: "check", command: "types", runs: 2, unmeasured: 0, runsPerHour: 1, cpuUserMs: 150_000, cpuSystemMs: 30_000, cpuStalledMs: 5, memoryPeakBytes: 300, pidsPeak: 9 });
    expect(check!.coresUsed.median).toBeCloseTo(1.5);
    expect(check!.coresUsed.p95).toBeCloseTo(1.95);
    expect(check!.coreWaitMs.median).toBeCloseTo(2000);
    expect(check!.coreWaitMs.p95).toBeCloseTo(2900);
    expect(machines[1]!.commands).toMatchObject([{ runs: 1, cpuUserMs: 7 }]);
  });

  test("without a known figure count as unmeasured and leave their sums null", () => {
    const [machine] = machinesOf({ commands: [command({}), command({})] });
    expect(machine!.commands).toMatchObject([{ runs: 2, unmeasured: 2, ...UNKNOWN, coresUsed: { median: null, p95: null } }]);
  });
});

test("the window takes a command by its end, a launch by its last reading and a sample by its time", () => {
  const [machine, ...others] = machinesOf({
    commands: [command({ endedAt: BEFORE }), command({ endedAt: WINDOW.from }), command({ endedAt: WINDOW.to })],
    launches: [
      launch("scout", "read-inside", { at: BEFORE }),
      launch("reviewer", "read-after"),
      launch("coder", "unread-inside"),
      launch("coder", "unread-before", { at: BEFORE }),
      // One session launched twice: the later reading is the second launch's alone.
      launch("orchestrator", "twice", { at: "2025-01-01T09:00:00.000Z" }),
      launch("orchestrator", "twice", { at: at(5) }),
    ],
    agentReadings: [reading("twice", BEFORE), reading("read-inside", at(2)), reading("read-after", at(3)), reading("twice", at(6)), reading("read-after", WINDOW.to)],
    machineSamples: [sample({ at: BEFORE }), sample({ at: WINDOW.from }), sample({ at: WINDOW.to })],
  });
  expect(others).toEqual([]);
  expect(machine!.commands.map((entry) => entry.runs)).toEqual([1]);
  expect(Object.fromEntries(Object.entries(machine!.roles).map(([role, sum]) => [role, sum.count]))).toEqual({ scout: 1, coder: 1, orchestrator: 1 });
  expect(machine!.samples).toBe(1);
});

test("role, task and wave usage sum the CPU and take the highest peak", () => {
  const [machine] = machinesOf({
    launches: [
      launch("coder", "t1", { usage: usage({ cpuUserMs: 10, cpuSystemMs: 1, memoryPeakBytes: 500 }) }),
      launch("scout", "s1", { usage: usage({ cpuUserMs: 20, memoryPeakBytes: 900, pidsPeak: 3 }) }),
      launch("scout", "s2"),
      launch("coder", "t9", { wave: null, usage: usage({ cpuUserMs: 5 }) }),
    ],
    // A gate names the task by its key, an agent's command by its id.
    commands: [command({ wave: "wave-a", task: "store", usage: usage({ cpuUserMs: 100, pidsPeak: 8 }) }), command({ wave: "wave-a", task: "t1", usage: usage({ cpuUserMs: 200, pidsPeak: 6 }) })],
  });
  const scouts = { count: 2, unmeasured: 1, usage: usage({ cpuUserMs: 20, memoryPeakBytes: 900, pidsPeak: 3 }) };
  const taskCommands = { count: 2, unmeasured: 0, usage: usage({ cpuUserMs: 300, pidsPeak: 8 }) };
  const nothing = { count: 0, unmeasured: 0, usage: UNKNOWN };
  expect(machine!.roles).toEqual({ coder: { count: 2, unmeasured: 0, usage: usage({ cpuUserMs: 15, cpuSystemMs: 1, memoryPeakBytes: 500 }) }, scout: scouts });
  const agentPeaks = usage({ cpuUserMs: 30, cpuSystemMs: 1, memoryPeakBytes: 900, pidsPeak: 3 });
  expect(machine!.tasks).toEqual([
    { wave: "wave-a", task: "t1", key: "store", agents: { count: 2, unmeasured: 0, usage: agentPeaks }, commands: taskCommands },
    { wave: null, task: "t9", key: null, agents: { count: 1, unmeasured: 0, usage: usage({ cpuUserMs: 5 }) }, commands: nothing },
  ]);
  expect(machine!.waves).toEqual([{ wave: "wave-a", tag: "tag/a", agents: { count: 3, unmeasured: 1, usage: agentPeaks }, commands: taskCommands }]);
});

test("launches recorded before machines were named form one entry with machine null", () => {
  const machines = machinesOf({ launches: [launch("coder", "t1", { machine: undefined }), launch("scout", "s1", { machine: undefined })] });
  expect(machines).toMatchObject([{ machine: null, roles: { coder: { count: 1, unmeasured: 1 }, scout: { count: 1, unmeasured: 1 } }, stalled: { cpu: null }, pressure: [], samples: 0, recorderCpuMs: null }]);
});

describe("samples", () => {
  test("of one span become one point: mean shares, lowest free memory, highest counts; empty spans are left out", () => {
    const [machine] = machinesOf({
      machineSamples: [
        sample({ at: at(30), cpuStalledShare: 1 }),
        sample({ at: at(0), cpuStalledShare: 0.2, memoryStalledShare: 0.1, memoryAvailableBytes: 800, heavy: { cpuStalledShare: 0.4, commands: 3 }, agents: { cpuStalledShare: null, running: 2 } }),
        sample({ at: at(0.5), cpuStalledShare: 0.6, memoryAvailableBytes: 600, heavy: { cpuStalledShare: 0.8, commands: 1 }, agents: { cpuStalledShare: 0.5, running: 7 } }),
      ],
    });
    const [first, second, ...others] = machine!.pressure;
    expect(others).toEqual([]);
    expect(first).toMatchObject({ at: at(0), agentsCpuStalledShare: 0.5, memoryStalledShare: 0.1, memoryAvailableBytes: 600, agentsRunning: 7, heavyCommands: 3 });
    expect(first!.cpuStalledShare).toBeCloseTo(0.4);
    expect(first!.heavyCpuStalledShare).toBeCloseTo(0.6);
    expect(second).toEqual({ at: at(30), cpuStalledShare: 1, heavyCpuStalledShare: null, agentsCpuStalledShare: null, memoryStalledShare: null, memoryAvailableBytes: null, agentsRunning: null, heavyCommands: null });
    expect(machine!.stalled.cpu).toBeCloseTo(0.6);
    expect(machine!.stalled).toMatchObject({ agentsCpu: 0.5, memory: 0.1 });
  });

  test("never make more than 120 points", () => {
    const everyTenSeconds = Array.from({ length: 720 }, (_, index) => sample({ at: at(index / 6) }));
    const [machine] = machinesOf({ machineSamples: everyTenSeconds });
    expect(machine!.samples).toBe(720);
    expect(machine!.pressure).toHaveLength(120);
  });

  test.each([
    ["is summed over the samples that carry it", [5, null, 7, undefined], 12],
    ["is null when no sample carries it", [null, undefined], null],
  ])("the sampler's own CPU time %s", (_name, figures, expected) => {
    const [machine] = machinesOf({ machineSamples: figures.map((recorderCpuMs) => sample({ recorderCpuMs })) });
    expect(machine!.recorderCpuMs).toBe(expected);
  });
});
