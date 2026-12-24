/**
 * The `taskTimes` section of the `insights` answer: where each task's time went, its rounds and its discarded work.
 * - Answers one entry per task of `tasks`, in their order; the types in `answers.ts` say which source gives which part
 * - What needs session files comes from the task's kept row (`CoderFigures.time`); a wave kept without it still lists
 *   its rounds, their times and costs null
 * - A gate's steps are measured commands too: those started within a gate run count as the gate's, never twice
 * - Rounds are cut at their starts, the first and last one open: the agent is launched before the first round is written,
 *   the merge gates and the agent's last reading come after the last one's work
 * - An agent reading counts from its launch's start, so a round's use is the difference of the last readings before its
 *   end and its start. A launch without a reading before the round is new to it, unless the round before is unmeasured
 * - Pure: `insights.ts` reads the waves and facts
 */
import type { CoderFigures, CommandFact, CommandUse, InsightTask, MachineUsage, RoundTrigger, TaskRound, TaskTime } from "../answers.ts";
import { sumAll, sumKnown } from "../agents/metrics.ts";
import type { AgentReading, GateFact, LaunchFact, RunFacts, RuntimeSpan } from "../base/run-facts.ts";
import type { InsightWave } from "./insights.ts";

const TEST_USES: readonly (CommandUse | null)[] = ["check", "suite", "probe"];
/** The triggers of a round that redoes the one before it. */
const REJECTING_TRIGGERS: readonly RoundTrigger[] = ["gates", "tests", "review", "protected"];

/** Before every ISO time. */
const OPEN_START = "";

/** `endedAt` null: open-ended. */
type RoundSpan = { startedAt: string; endedAt: string | null };
/** A launch of the task's agent with its readings, oldest first. */
type MeasuredLaunch = { at: string; readings: { at: string; cpuMs: number | null }[] };
/** What the facts hold about one task. */
type TaskFacts = { agent: string | null; slotWaits: readonly RuntimeSpan[]; gates: readonly GateFact[]; commands: readonly CommandFact[]; launches: readonly MeasuredLaunch[] };
type FactsIndex = {
  slotWaits: Map<string | null, RuntimeSpan[]>;
  gates: Map<string, GateFact[]>;
  commands: Map<string, CommandFact[]>;
  launches: Map<string, LaunchFact[]>;
  readings: Map<string, AgentReading[]>;
};

export function taskTimesOf(tasks: readonly InsightTask[], waves: readonly InsightWave[], facts: RunFacts): TaskTime[] {
  const index = indexFacts(facts);
  const wavesById = new Map(waves.map((wave) => [wave.id, wave]));
  return tasks.map(({ wave, key }) => taskTime(wavesById.get(wave)!, key, index));
}

function taskTime(wave: InsightWave, key: string, index: FactsIndex): TaskTime {
  const task = wave.tasks.find((candidate) => candidate.key === key)!;
  const row = wave.table.rows.find((candidate) => candidate.coder !== undefined && candidate.id === `${candidate.role}:${task.id}`);
  const facts = taskFacts(wave.id, task, row?.id ?? null, index);
  const time = row?.coder?.time ?? null;
  const isUnmerged = task.state === "cancelled" || (wave.ended !== null && task.state !== "done");
  const rounds = row?.coder === undefined ? [] : taskRounds(row.coder, facts, isUnmerged);
  return {
    wave: wave.id,
    key,
    queuedMs: queuedMs(facts),
    modelMs: time?.modelMs ?? null,
    toolsMs: time === null || time.toolsMs === null ? null : Math.max(0, time.toolsMs - ownTestRunsMs(facts)),
    testsMs: testsMs(facts),
    reviewMs: time?.reviewMs ?? null,
    rounds,
    discarded: discardedWork(rounds),
  };
}

function indexFacts(facts: RunFacts): FactsIndex {
  return {
    slotWaits: Map.groupBy(facts.spans.filter((span) => span.kind === "slot_wait"), (span) => span.agent),
    gates: Map.groupBy(facts.gates, taskOfFact),
    commands: Map.groupBy(facts.commands, taskOfFact),
    launches: Map.groupBy(facts.launches, (launch) => launch.agent),
    readings: Map.groupBy(facts.agentReadings, (reading) => reading.session),
  };
}

/** Task keys are unique within a wave only. */
const taskOfFact = ({ wave, task }: { wave: string | null; task: string | null }): string => `${wave}/${task}`;

/** A gate fact names a wave's task by its key; a command's task is taken by key or id. */
function taskFacts(wave: string, task: { key: string; id: string }, agent: string | null, index: FactsIndex): TaskFacts {
  const names = [...new Set([task.key, task.id])].map((name) => taskOfFact({ wave, task: name }));
  return {
    agent,
    slotWaits: agent === null ? [] : (index.slotWaits.get(agent) ?? []),
    gates: names.flatMap((name) => index.gates.get(name) ?? []),
    commands: names.flatMap((name) => index.commands.get(name) ?? []),
    launches: agent === null ? [] : measuredLaunches(index.launches.get(agent) ?? [], index.readings),
  };
}

/** Each reading belongs to the latest launch of its session at or before it. */
function measuredLaunches(launches: readonly LaunchFact[], readingsBySession: FactsIndex["readings"]): MeasuredLaunch[] {
  const ordered = launches.toSorted((first, second) => first.at.localeCompare(second.at));
  return ordered.map((launch, position) => {
    const next = ordered.slice(position + 1).find((later) => later.session === launch.session);
    const span: RoundSpan = { startedAt: launch.at, endedAt: next?.at ?? null };
    const readings = (readingsBySession.get(launch.session) ?? []).filter((reading) => isWithin(reading.at, span));
    return { at: launch.at, readings: readings.map(({ at, usage }) => ({ at, cpuMs: cpuMs(usage) })) };
  });
}

// Times

const durationMs = (from: string, to: string): number => Date.parse(to) - Date.parse(from);
const cpuMs = (usage: MachineUsage): number | null => sumAll([usage.cpuUserMs, usage.cpuSystemMs]);
const isWithin = (at: string, { startedAt, endedAt }: RoundSpan): boolean => at >= startedAt && (endedAt === null || at < endedAt);

/** The gate run the command is a step of. */
function gateOf(command: CommandFact, gates: readonly GateFact[]): GateFact | undefined {
  return gates.find((gate) => command.startedAt >= gate.startedAt && command.startedAt <= gate.endedAt);
}

function queuedMs({ slotWaits, gates, commands }: TaskFacts): number | null {
  const coreWaits = commands.flatMap((command) => {
    if (command.booking === null) return [];
    const { askedAt, gotAt } = command.booking;
    const gate = gateOf(command, gates);
    // The wait until its gate started is the gate's queue time already.
    const from = gate !== undefined && gate.startedAt > askedAt ? gate.startedAt : askedAt;
    return [Math.max(0, durationMs(from, gotAt))];
  });
  return sumKnown([
    ...slotWaits.map((wait) => durationMs(wait.startedAt, wait.endedAt)),
    ...gates.map((gate) => durationMs(gate.queuedAt, gate.startedAt)),
    ...coreWaits,
  ]);
}

/** The task's test commands outside its gate runs. */
function testRuns({ gates, commands }: TaskFacts): CommandFact[] {
  return commands.filter((command) => TEST_USES.includes(command.use) && gateOf(command, gates) === undefined);
}

function testsMs(facts: TaskFacts): number | null {
  return sumKnown([...facts.gates, ...testRuns(facts)].map((run) => durationMs(run.startedAt, run.endedAt)));
}

/** The time the agent's tool calls spent on its own test runs, their wait for cores included. */
function ownTestRunsMs(facts: TaskFacts): number {
  const ownRuns = testRuns(facts).filter((command) => command.agent === null || command.agent === facts.agent);
  return ownRuns.reduce((total, run) => total + durationMs(run.booking?.askedAt ?? run.startedAt, run.endedAt), 0);
}

// Rounds

function taskRounds(coder: CoderFigures, facts: TaskFacts, isUnmerged: boolean): TaskRound[] {
  const recorded = coder.time?.rounds ?? untimedRounds(coder);
  const rounds: TaskRound[] = [];
  for (const [position, { round, trigger, startedAt, endedAt, cost }] of recorded.entries()) {
    const next = recorded[position + 1];
    const span = startedAt === null ? null : { startedAt: position === 0 ? OPEN_START : startedAt, endedAt: next?.startedAt ?? null };
    const isPreviousUnmeasured = rounds.at(-1)?.agentCpuMs === null;
    rounds.push({
      round,
      cause: trigger,
      startedAt,
      endedAt,
      agentCpuMs: span === null ? null : agentCpuMs(span, facts.launches, isPreviousUnmeasured),
      commandCpuMs: span === null ? null : commandCpuMs(span, facts),
      cost,
      discarded: isUnmerged || (next !== undefined && REJECTING_TRIGGERS.includes(next.trigger)),
    });
  }
  return rounds;
}

/** The rounds of a wave kept before their times were. */
function untimedRounds(coder: CoderFigures) {
  return [{ round: 1, trigger: "start" as const }, ...coder.rounds].map((round) => ({ ...round, startedAt: null, endedAt: null, cost: null }));
}

/** What the agent's launches used within `round`; null when a launch that served it has no known reading. */
function agentCpuMs(round: RoundSpan, launches: readonly MeasuredLaunch[], isPreviousUnmeasured: boolean): number | null {
  const parts = launches.flatMap(({ at, readings }): (number | null)[] => {
    const isLaunchedWithin = isWithin(at, round);
    if (readings.length === 0) return isLaunchedWithin ? [null] : [];
    const before = readings.findLast((reading) => reading.at <= round.startedAt);
    const last = readings.findLast((reading) => round.endedAt === null || reading.at <= round.endedAt);
    if (last === undefined || last === before) return [];
    if (before !== undefined) return [last.cpuMs === null || before.cpuMs === null ? null : last.cpuMs - before.cpuMs];
    const isStartUnknown = !isLaunchedWithin && isPreviousUnmeasured;
    return [isStartUnknown ? null : last.cpuMs];
  });
  return parts.length === 0 ? null : sumAll(parts);
}

/** What the commands started within `round` used; 0 without one only where the task's commands are measured and no gate ran. */
function commandCpuMs(round: RoundSpan, { commands, gates }: TaskFacts): number | null {
  const started = commands.filter((command) => isWithin(command.startedAt, round));
  const isKnownIdle = commands.length > 0 && !gates.some((gate) => isWithin(gate.startedAt, round));
  if (started.length === 0) return isKnownIdle ? 0 : null;
  return sumAll(started.map((command) => cpuMs(command.usage)));
}

function discardedWork(rounds: readonly TaskRound[]): TaskTime["discarded"] {
  const discarded = rounds.filter((round) => round.discarded);
  const total = (figure: "agentCpuMs" | "commandCpuMs" | "cost") => (rounds.length === 0 ? null : sumAll(discarded.map((round) => round[figure])));
  return { rounds: discarded.length, agentCpuMs: total("agentCpuMs"), commandCpuMs: total("commandCpuMs"), cost: total("cost") };
}
