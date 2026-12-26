/**
 * The `machine` section of the `insights` answer: per machine what commands and agents used and how long work was
 * stalled for a core or memory within a time window.
 * - Pure: `insights.ts` reads the facts, whose `machineSamples` are those of `window`; its commands and launches are
 *   the whole scope's, so the window is applied here: a command by its end, a launch by its last reading
 * - A launch without a reading counts by its start, as unmeasured: it must show as unknown, not vanish
 * - A fact names a task by id or by key: both are one task where a wave of the scope knows it
 * - A sum or peak of nothing known is null, never 0
 * - Holds the formats of these figures that `insights-card.ts` and `plan-report.ts` both print
 */
import { TASK_ROLES, type AgentType, type CommandFact, type CommandInsight, type Insights, type MachineInsight, type MachineSample, type MachineUsage, type PressurePoint, type Spread, type SubjectUsage, type UsageSum } from "../answers.ts";
import { known, sumKnown } from "../agents/metrics.ts";
import { coresUsed } from "../base/machine-usage.ts";
import type { LaunchFact, RunFacts, TimeWindow } from "../base/run-facts.ts";
import { quantile } from "../base/util.ts";
import type { InsightWave } from "./insights.ts";

export const BYTES_PER_GIB = 1024 ** 3;
export const UNKNOWN = "unknown";
export const orUnknown = <Value>(value: Value | null, shown: (value: Value) => string): string => (value === null ? UNKNOWN : shown(value));
/** The note behind a count of runs or launches without a reading; empty without any. */
export const unmeasuredText = (count: number): string => (count === 0 ? "" : ` (${count} unmeasured)`);

const HOUR_MS = 3_600_000;
const MAX_PRESSURE_POINTS = 120;
const P95 = 0.95;
const UNKNOWN_USAGE: MachineUsage = { cpuUserMs: null, cpuSystemMs: null, cpuStalledMs: null, memoryPeakBytes: null, pidsPeak: null };

/** What one launch or command used, and for whom. */
type Work = { machine: string | null; wave: string | null; task: string | null; usage: MachineUsage };
type AgentWork = Work & { role: AgentType };
type CommandWork = Work & { fact: CommandFact };

export function machineInsightOf(waves: readonly InsightWave[], facts: RunFacts, window: TimeWindow): Insights["machine"] {
  const agents = agentWorkOf(waves, facts, window);
  const commands = facts.commands.filter((fact) => isWithin(window, fact.endedAt)).map((fact): CommandWork => ({ machine: fact.machine, wave: fact.wave, task: fact.task, usage: fact.usage, fact }));
  const samples = facts.machineSamples.filter((sample) => isWithin(window, sample.at));

  const agentsByMachine = Map.groupBy(agents, (work) => work.machine);
  const commandsByMachine = Map.groupBy(commands, (work) => work.machine);
  const samplesByMachine = Map.groupBy(samples, (sample): string | null => sample.machine);
  const machines = new Set([...commandsByMachine.keys(), ...agentsByMachine.keys(), ...samplesByMachine.keys()]);
  return {
    ...window,
    machines: [...machines].map((machine) =>
      machineOf(machine, { waves, window, agents: agentsByMachine.get(machine) ?? [], commands: commandsByMachine.get(machine) ?? [], samples: samplesByMachine.get(machine) ?? [] }),
    ),
  };
}

type MachineFacts = { waves: readonly InsightWave[]; window: TimeWindow; agents: AgentWork[]; commands: CommandWork[]; samples: MachineSample[] };

function machineOf(machine: string | null, { waves, window, agents, commands, samples }: MachineFacts): MachineInsight {
  return {
    machine,
    commands: commandsOf(commands, window),
    roles: Object.fromEntries([...Map.groupBy(agents, (work) => work.role)].map(([role, works]) => [role, usageSum(works)])),
    tasks: tasksOf(waves, agents, commands),
    waves: usageBySubject(agents, commands, (work) => work.wave).map(({ subject, usage }) => ({ wave: subject, tag: waves.find((wave) => wave.id === subject)?.tag ?? null, ...usage })),
    stalled: stalledOf(samples),
    pressure: pressureOf(samples, window),
    samples: samples.length,
    recorderCpuMs: sumKnown(samples.map((sample) => sample.recorderCpuMs ?? null)),
  };
}

function isWithin(window: TimeWindow, at: string): boolean {
  return at >= window.from && at < window.to;
}

// Agents

/** The launches of the window. */
function agentWorkOf(waves: readonly InsightWave[], facts: RunFacts, window: TimeWindow): AgentWork[] {
  const lastReadings = lastReadingTimes(facts);
  const taskByAgent = new Map(waves.flatMap((wave) => wave.runs.map((run) => [run.id, run.task] as const)));
  return facts.launches
    .filter((launch) => isWithin(window, lastReadings.get(launch) ?? launch.at))
    .map((launch) => ({ machine: launch.machine ?? null, wave: launch.wave, task: taskByAgent.get(launch.agent) ?? ownTask(launch), usage: launch.usage ?? UNKNOWN_USAGE, role: launch.role }));
}

/** When each launch was last read; a reading belongs to the latest launch of its session at or before it, as `readRunFacts` joins them. */
function lastReadingTimes(facts: RunFacts): Map<LaunchFact, string> {
  const launchesBySession = Map.groupBy(facts.launches, (launch) => launch.session);
  const times = new Map<LaunchFact, string>();
  for (const { session, at } of facts.agentReadings) {
    const launchesBefore = (launchesBySession.get(session) ?? []).filter((launch) => launch.at <= at);
    const launch = launchesBefore.toSorted((first, second) => first.at.localeCompare(second.at)).at(-1);
    if (launch !== undefined && at >= (times.get(launch) ?? at)) times.set(launch, at);
  }
  return times;
}

/** The task a coder's or documenter's handle (`<role>:<task id>`) names; null for any other agent. */
function ownTask({ agent, role }: LaunchFact): string | null {
  const isTaskAgent = TASK_ROLES.some((taskRole) => taskRole === role);
  return isTaskAgent ? agent.slice(`${role}:`.length) : null;
}

// Commands

function commandsOf(commands: readonly CommandWork[], window: TimeWindow): CommandInsight[] {
  const groups = Map.groupBy(commands, ({ fact }) => JSON.stringify([fact.use, fact.command]));
  const cpuMs = (command: CommandInsight) => sumKnown([command.cpuUserMs, command.cpuSystemMs]) ?? -1;
  return [...groups.values()].map((runs) => commandOf(runs, window)).sort((first, second) => cpuMs(second) - cpuMs(first));
}

function commandOf(runs: readonly CommandWork[], window: TimeWindow): CommandInsight {
  const { use, command } = runs[0]!.fact;
  const { count, unmeasured, usage } = usageSum(runs);
  const facts = runs.map((run) => run.fact);
  const windowHours = (Date.parse(window.to) - Date.parse(window.from)) / HOUR_MS;
  return { use, command, runs: count, unmeasured, runsPerHour: count / windowHours, ...usage, coresUsed: spreadOf(facts.map(coresUsed)), coreWaitMs: spreadOf(facts.map(coreWaitMs)) };
}

function coreWaitMs({ booking }: CommandFact): number | null {
  return booking === null ? null : Date.parse(booking.gotAt) - Date.parse(booking.askedAt);
}

function spreadOf(values: readonly (number | null)[]): Spread {
  const sorted = known(values).sort((first, second) => first - second);
  return { median: quantile(sorted, 0.5), p95: quantile(sorted, P95) };
}

// Usage per subject

function tasksOf(waves: readonly InsightWave[], agents: readonly Work[], commands: readonly Work[]): MachineInsight["tasks"] {
  const keyOf = ({ wave, task }: Work) => waves.find(({ id }) => id === wave)?.tasks.find(({ id, key }) => id === task || key === task)?.key ?? null;
  const subjectOf = (work: Work) => (work.task === null ? null : JSON.stringify([work.wave, keyOf(work) ?? work.task]));
  return usageBySubject(agents, commands, subjectOf).map(({ first, usage }) => ({ wave: first.wave, task: first.task!, key: keyOf(first), ...usage }));
}

/** One entry per subject `subjectOf` names, with the first work done for it; work of subject null is left out. */
function usageBySubject(agents: readonly Work[], commands: readonly Work[], subjectOf: (work: Work) => string | null): { subject: string; first: Work; usage: SubjectUsage }[] {
  const agentsBySubject = Map.groupBy(agents, subjectOf);
  const commandsBySubject = Map.groupBy(commands, subjectOf);
  const subjects = new Set([...agentsBySubject.keys(), ...commandsBySubject.keys()]);
  return [...subjects].flatMap((subject) => {
    if (subject === null) return [];
    const agentWork = agentsBySubject.get(subject) ?? [];
    const commandWork = commandsBySubject.get(subject) ?? [];
    return [{ subject, first: [...agentWork, ...commandWork][0]!, usage: { agents: usageSum(agentWork), commands: usageSum(commandWork) } }];
  });
}

function usageSum(works: readonly Work[]): UsageSum {
  const usages = works.map((work) => work.usage);
  const isUnmeasured = (usage: MachineUsage) => Object.values(usage).every((figure) => figure === null);
  return {
    count: usages.length,
    unmeasured: usages.filter(isUnmeasured).length,
    usage: {
      cpuUserMs: sumKnown(usages.map((usage) => usage.cpuUserMs)),
      cpuSystemMs: sumKnown(usages.map((usage) => usage.cpuSystemMs)),
      cpuStalledMs: sumKnown(usages.map((usage) => usage.cpuStalledMs)),
      memoryPeakBytes: highestKnown(usages.map((usage) => usage.memoryPeakBytes)),
      pidsPeak: highestKnown(usages.map((usage) => usage.pidsPeak)),
    },
  };
}

// Samples

function stalledOf(samples: readonly MachineSample[]): MachineInsight["stalled"] {
  return {
    cpu: meanKnown(samples.map((sample) => sample.cpuStalledShare)),
    heavyCpu: meanKnown(samples.map((sample) => sample.heavy?.cpuStalledShare ?? null)),
    agentsCpu: meanKnown(samples.map((sample) => sample.agents?.cpuStalledShare ?? null)),
    memory: meanKnown(samples.map((sample) => sample.memoryStalledShare)),
  };
}

/** The window's equal spans that hold a sample, oldest first, each at its start. */
function pressureOf(samples: readonly MachineSample[], window: TimeWindow): PressurePoint[] {
  const fromMs = Date.parse(window.from);
  const spanMs = (Date.parse(window.to) - fromMs) / MAX_PRESSURE_POINTS;
  const samplesBySpan = Map.groupBy(samples, (sample) => Math.floor((Date.parse(sample.at) - fromMs) / spanMs));
  const spans = [...samplesBySpan].sort(([first], [second]) => first - second);
  return spans.map(([span, spanSamples]) => pressurePoint(new Date(fromMs + span * spanMs).toISOString(), spanSamples));
}

function pressurePoint(at: string, samples: readonly MachineSample[]): PressurePoint {
  const stalled = stalledOf(samples);
  return {
    at,
    cpuStalledShare: stalled.cpu,
    heavyCpuStalledShare: stalled.heavyCpu,
    agentsCpuStalledShare: stalled.agentsCpu,
    memoryStalledShare: stalled.memory,
    memoryAvailableBytes: lowestKnown(samples.map((sample) => sample.memoryAvailableBytes)),
    agentsRunning: highestKnown(samples.map((sample) => sample.agents?.running ?? null)),
    heavyCommands: highestKnown(samples.map((sample) => sample.heavy?.commands ?? null)),
  };
}

function meanKnown(values: readonly (number | null)[]): number | null {
  const sum = sumKnown(values);
  return sum === null ? null : sum / known(values).length;
}

function highestKnown(values: readonly (number | null)[]): number | null {
  const figures = known(values);
  return figures.length === 0 ? null : figures.reduce((highest, figure) => Math.max(highest, figure));
}

function lowestKnown(values: readonly (number | null)[]): number | null {
  const figures = known(values);
  return figures.length === 0 ? null : figures.reduce((lowest, figure) => Math.min(lowest, figure));
}
