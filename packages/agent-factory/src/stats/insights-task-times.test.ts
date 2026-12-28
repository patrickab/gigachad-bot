/** The task times of a hand-built wave and its run facts: `taskTimesOf` through `Insights`' own types, no store read. */
import { describe, expect, test } from "bun:test";
import type { CoderTime, CommandFact, MachineUsage, RoundTrigger, TaskTime, WaveTableRow } from "../answers.ts";
import type { GateFact, LaunchFact, RunFacts } from "../base/run-facts.ts";
import type { InsightWave } from "./insights.ts";
import { taskTimesOf } from "./insights-task-times.ts";

const WAVE = "wave-1";
const TASK_ID = "task-1";
const CODER = `coder:${TASK_ID}`;
const SESSION = "session-1";
const SECOND_MS = 1000;

/** ISO time `seconds` after the fixture's start. */
const at = (seconds: number): string => new Date(Date.parse("2025-01-01T10:00:00.000Z") + seconds * SECOND_MS).toISOString();
const usage = (cpuUserMs: number | null, cpuSystemMs: number | null = 0): MachineUsage => ({ cpuUserMs, cpuSystemMs, cpuStalledMs: null, memoryPeakBytes: null, pidsPeak: null });

const NO_FACTS: RunFacts = { coveredWaves: [], launches: [], spans: [], gates: [], providerEvents: [], specInputs: [], merges: [], waves: [], contextChanges: [], orchestratorTurns: [], handOvers: [], commands: [], agentReadings: [], machineSamples: [] };

function launch(seconds: number, session = SESSION): LaunchFact {
  const chars = { systemPrompt: 0, brief: 0, map: 0, contracts: 0, other: 0 };
  return { at: at(seconds), agent: CODER, role: "coder", wave: WAVE, plan: null, model: null, provider: null, chars, session, tier: null, thinking: null, release: null, parts: [], prices: null, usage: null };
}
const reading = (seconds: number, cpu: MachineUsage, session = SESSION) => ({ at: at(seconds), session, machine: "m", usage: cpu });

function command(from: number, to: number, changes: Partial<CommandFact> = {}): CommandFact {
  return { wave: WAVE, plan: null, task: "a", agent: CODER, machine: "m", use: "suite", command: "test", booking: null, startedAt: at(from), endedAt: at(to), exit: 0, limited: true, usage: usage(100), ...changes };
}
function gate(queued: number, started: number, ended: number): GateFact {
  return { kind: "task", wave: WAVE, plan: null, task: "a", queuedAt: at(queued), startedAt: at(started), endedAt: at(ended), steps: [], passed: true, tests: null, flaky: [] };
}

/** Rounds of 100 s each from second 0, opened by `triggers`, one dollar per round's number. */
function roundsOf(triggers: readonly RoundTrigger[]): CoderTime["rounds"] {
  return triggers.map((trigger, index) => ({ round: index + 1, trigger, startedAt: at(index * 100), endedAt: at((index + 1) * 100), cost: index + 1 }));
}

type WaveInput = { triggers?: RoundTrigger[]; time?: Partial<CoderTime> | null; state?: InsightWave["tasks"][number]["state"]; ended?: string | null };

/** The times of the wave's one task `a`; `time` null: a wave kept before it was recorded. */
function taskTime(facts: Partial<RunFacts>, { triggers = ["start"], time = {}, state = "done", ended = at(1000) }: WaveInput = {}): TaskTime {
  const rounds = triggers.slice(1).map((trigger, index) => ({ round: index + 2, trigger }));
  const kept = time === null ? {} : { time: { modelMs: 40_000, toolsMs: 30_000, reviewMs: 9000, rounds: roundsOf(triggers), ...time } };
  const row: WaveTableRow = {
    role: "coder", name: "a", id: CODER, tier: null, model: null, figures: null, wallMs: null, cost: null,
    coder: { outputBeforeFirstChange: null, linesChanged: null, linesPerThousandOutput: null, rounds, ...kept },
  };
  const table = { wave: WAVE, tag: "t", plan: "", at: at(0), rows: [row], byRole: {}, flow: { coders: null, longestChain: null, idleMs: 0 }, estimated: "" };
  const wave: InsightWave = { id: WAVE, tag: "t", plan: "", began: at(0), ended, table, runs: [], tasks: [{ key: "a", id: TASK_ID, state, time: null }], titles: {}, specifications: [], mergedAt: null, queued: { ms: 0, since: null }, mergeHold: { ms: 0, since: null }, reviews: [], rests: { phases: [], questions: [], isAtRest: true } };
  const task = { wave: WAVE, key: "a", title: "a", durationMs: null, cost: null, rounds: triggers.length };
  return taskTimesOf([task], [wave], { ...NO_FACTS, ...facts })[0]!;
}

describe("where a task's time went", () => {
  test("each part comes from its source, a gate's own commands counted once", () => {
    const time = taskTime({
      spans: [
        { wave: WAVE, kind: "slot_wait", agent: CODER, startedAt: at(0), endedAt: at(2) },
        { wave: WAVE, kind: "slot_wait", agent: `reviewer:${WAVE}`, startedAt: at(0), endedAt: at(50) },
        { wave: WAVE, kind: "review_wait", agent: CODER, startedAt: at(60), endedAt: at(70) },
      ],
      gates: [gate(20, 25, 35)],
      commands: [
        // The agent's own test run waited 3 s for cores and ran 4 s; a browser run is no test.
        command(13, 17, { booking: { cores: 2, askedAt: at(10), gotAt: at(13) } }),
        command(17, 19, { use: "browser" }),
        // The gate's step waited from within the gate's queue 1 s into its run.
        command(26, 34, { use: "check", booking: { cores: 2, askedAt: at(22), gotAt: at(26) } }),
        // The reviewer's probe, not one of the coder's tool calls.
        command(40, 45, { use: "probe", agent: `reviewer:${WAVE}`, task: TASK_ID }),
        command(0, 90, { task: "b" }),
        command(0, 90, { wave: "wave-2" }),
      ],
    });
    expect(time).toMatchObject({ queuedMs: (2 + 5 + 3 + 1) * SECOND_MS, modelMs: 40_000, toolsMs: 30_000 - 7 * SECOND_MS, testsMs: (10 + 4 + 5) * SECOND_MS, reviewMs: 9000 });
  });

  test("a missing source is null", () => {
    expect(taskTime({})).toMatchObject({ queuedMs: null, testsMs: null, modelMs: 40_000 });
    const keptBefore = taskTime({ gates: [gate(0, 1, 3)] }, { time: null, triggers: ["start", "review"] });
    const unknown = { startedAt: null, endedAt: null, agentCpuMs: null, commandCpuMs: null, cost: null };
    expect(keptBefore).toMatchObject({ queuedMs: 1000, testsMs: 2000, modelMs: null, toolsMs: null, reviewMs: null });
    expect(keptBefore.rounds).toEqual([{ round: 1, cause: "start", ...unknown, discarded: true }, { round: 2, cause: "review", ...unknown, discarded: false }]);
    expect(keptBefore.discarded).toEqual({ rounds: 1, agentCpuMs: null, commandCpuMs: null, cost: null });
  });
});

describe("a task's rounds", () => {
  test("carry their cause, times, cost and the CPU time around and within them", () => {
    const { rounds } = taskTime(
      {
        // A second launch serves the third round, recorded just before it opened.
        launches: [launch(-1), launch(198)],
        agentReadings: [reading(50, usage(200, 20)), reading(90, usage(300, 30)), reading(190, usage(1000, 100)), reading(290, usage(5, 1)), reading(310, usage(7, 1))],
        commands: [command(10, 20, { usage: usage(100, 10) }), command(95, 105, { usage: usage(200, 20) }), command(305, 306, { usage: usage(1, 1) })],
      },
      { triggers: ["start", "review", "message"] },
    );
    expect(rounds).toEqual([
      { round: 1, cause: "start", startedAt: at(0), endedAt: at(100), agentCpuMs: 330, commandCpuMs: 330, cost: 1, discarded: true },
      { round: 2, cause: "review", startedAt: at(100), endedAt: at(200), agentCpuMs: 770, commandCpuMs: 0, cost: 2, discarded: false },
      { round: 3, cause: "message", startedAt: at(200), endedAt: at(300), agentCpuMs: 8, commandCpuMs: 2, cost: 3, discarded: false },
    ]);
  });

  const TWO_ROUNDS = { triggers: ["start", "gates"] as RoundTrigger[] };
  test.each<[string, Partial<RunFacts>, (number | null)[]]>([
    ["no readings", { launches: [launch(-1)] }, [null, null]],
    ["a failed reading", { launches: [launch(-1)], agentReadings: [reading(90, usage(null)), reading(190, usage(500))] }, [null, null]],
    ["no reading between the rounds", { launches: [launch(-1)], agentReadings: [reading(190, usage(500))] }, [null, null]],
    ["one of a round's launches unread", { launches: [launch(-1), launch(50, "lost")], agentReadings: [reading(90, usage(300)), reading(190, usage(500))] }, [null, 200]],
  ])("agent CPU time is unknown with %s", (_, facts, expected) => {
    expect(taskTime(facts, TWO_ROUNDS).rounds.map((round) => round.agentCpuMs)).toEqual(expected);
  });

  test.each<[string, Partial<RunFacts>, (number | null)[]]>([
    ["no command of the task is recorded", {}, [null, null]],
    ["a gate ran without a recorded command", { gates: [gate(110, 111, 120)], commands: [command(10, 20)] }, [100, null]],
    ["one of its commands is unmeasured", { commands: [command(10, 20), command(30, 40, { usage: usage(null) }), command(110, 120)] }, [null, 100]],
  ])("command CPU time is unknown when %s", (_, facts, expected) => {
    expect(taskTime(facts, TWO_ROUNDS).rounds.map((round) => round.commandCpuMs)).toEqual(expected);
  });
});

describe("discarded work", () => {
  test.each<[RoundTrigger, boolean]>([
    ["gates", true], ["tests", true], ["review", true], ["protected", true],
    ["conflict", false], ["map", false], ["message", false], ["retry", false],
  ])("a round followed by one opened by %s: %p", (trigger, isDiscarded) => {
    expect(taskTime({}, { triggers: ["start", trigger] }).rounds.map((round) => round.discarded)).toEqual([isDiscarded, false]);
  });

  test.each<[string, WaveInput, boolean]>([
    ["cancelled in a live wave", { state: "cancelled", ended: null }, true],
    ["left blocked by an ended wave", { state: "blocked" }, true],
    ["still blocked in a live wave", { state: "blocked", ended: null }, false],
  ])("every round of a task %s", (_, input, isDiscarded) => {
    const { rounds } = taskTime({}, { triggers: ["start", "message"], ...input });
    expect(rounds.map((round) => round.discarded)).toEqual([isDiscarded, isDiscarded]);
  });

  test("its sums are null as soon as a part is unknown", () => {
    const triggers: RoundTrigger[] = ["start", "gates", "review"];
    const facts = { launches: [launch(-1)], agentReadings: [reading(90, usage(300)), reading(190, usage(500))], commands: [command(10, 20), command(110, 120)] };
    expect(taskTime(facts, { triggers }).discarded).toEqual({ rounds: 2, agentCpuMs: 500, commandCpuMs: 200, cost: 3 });
    const costless = roundsOf(triggers).map((round) => (round.round === 2 ? { ...round, cost: null } : round));
    const withUnknowns = { ...facts, agentReadings: facts.agentReadings.slice(1), commands: [command(10, 20), command(110, 120, { usage: usage(null) })] };
    expect(taskTime(withUnknowns, { triggers, time: { rounds: costless } }).discarded).toEqual({ rounds: 2, agentCpuMs: null, commandCpuMs: null, cost: null });
  });
});
