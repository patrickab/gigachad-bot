/**
 * The `figures.export` answer (contract factory-figures-answer): one row per finished wave, its tasks, agents and
 * reviews, and per recorded gate run, for programs that keep the figures. The figures come from the computations behind
 * `insights` and from the waves' kept tables; no row holds free text.
 */
import { createHash } from "node:crypto";
import { ANSWER_VERSIONS, type FiguresAgentRow, type FiguresExport, type FiguresFlow, type FiguresGateRow, type FiguresReviewRow, type FiguresTaskRow, type FiguresWaveRow, type SeverityCount, type State, type TaskTime, type WaveFlow, type WaveTableRow } from "../answers.ts";
import { ownFactoryRoot, releaseOfPath } from "../base/release-roots.ts";
import { readRunFacts, type GateFact, type LaunchFact, type RunFacts } from "../base/run-facts.ts";
import { newFindings } from "../task/findings.ts";
import type { EndedFold, JudgedReview } from "../wave/wave-record.ts";
import { listWaves } from "../wave/wave-store.ts";
import { measuresOf } from "./insights-comparison.ts";
import { launchComposition, parallelismOf } from "./insights-roles.ts";
import { gateDurations, isFailedCheck, runtimeOf } from "./insights-runtime.ts";
import { taskTimesOf } from "./insights-task-times.ts";
import { insightWaveOf, isKeptWave, isoTime, tasksOf, type InsightWave } from "./insights.ts";

/** A finished wave: its record and as the insights sections read it. */
type FinishedWave = { fold: EndedFold; wave: InsightWave };

/** `from`: ISO; only the waves and gate runs that ended at or after it, by default all. */
export async function figuresExport({ from }: { from?: string } = {}): Promise<FiguresExport> {
  const fromMs = from === undefined ? -Infinity : Date.parse(isoTime("figures.export: from", from));
  const at = new Date().toISOString();
  const [files, facts] = await Promise.all([listWaves({ scope: "all" }), readRunFacts("all")]);
  const endedFiles = files.filter(isKeptWave).filter(({ fold }) => Date.parse(fold.kept.ended) >= fromMs);
  const finished = await Promise.all(endedFiles.map(async (file) => ({ fold: file.fold, wave: await insightWaveOf(file) })));
  const gates = facts.gates.filter((gate) => Date.parse(gate.endedAt) >= fromMs);
  const taskIds = new Map(files.flatMap(({ fold }) => fold.tasks.map((task) => [`${fold.id}/${task.key}`, task.id])));
  return {
    version: ANSWER_VERSIONS["figures.export"],
    release: releaseOfPath(ownFactoryRoot),
    at,
    waves: waveRows(finished, facts, at),
    tasks: taskRows(finished, facts),
    agents: agentRows(finished, facts),
    reviews: finished.flatMap(({ fold }) => reviewRows(fold)),
    workspaceReviews: [],
    gates: gates.map((gate) => gateRow(gate, taskIds)),
  };
}

function waveRows(finished: readonly FinishedWave[], facts: RunFacts, at: string): FiguresWaveRow[] {
  const waves = finished.map(({ wave }) => wave);
  const measures = measuresOf(waves, facts, at);
  const runtimes = runtimeOf(waves, facts, at, "all").waves;
  const parallelism = parallelismOf(waves, at).waves;
  return finished.map(({ fold }, index) => {
    const { release, reviews: _reviews, ...measured } = measures[index]!;
    const breakdown = runtimes[index]!.breakdown;
    const { wallMs, agentMs } = parallelism[index]!;
    return {
      ...measured,
      launchRelease: release,
      // A wave gets its kept record at a final stage only.
      stage: fold.stage as FiguresWaveRow["stage"],
      isCovered: breakdown !== null,
      beganAt: fold.kept.began,
      endedAt: fold.kept.ended,
      wallMs,
      runtimeParts: breakdown === null ? null : entriesOf(breakdown.parts).map(([part, { ms }]) => ({ part, ms })),
      agentMs,
      flow: flowRow(fold.kept.table.flow),
    };
  });
}

function flowRow({ longestChain, ...flow }: WaveFlow): FiguresFlow {
  if (longestChain === null) return { ...flow, longestChain };
  const notCodingMs = entriesOf(longestChain.notCodingMs).map(([state, ms]) => ({ state, ms }));
  return { ...flow, longestChain: { ...longestChain, notCodingMs } };
}

function taskRows(finished: readonly FinishedWave[], facts: RunFacts): FiguresTaskRow[] {
  const waves = finished.map(({ wave }) => wave);
  const insightTasks = waves.flatMap((wave) => tasksOf(wave).tasks);
  const times = taskTimesOf(insightTasks, waves, facts);
  const keptTasks = new Map(finished.flatMap(({ fold }) => fold.kept.tasks.map((task) => [`${fold.id}/${task.key}`, task])));
  return insightTasks.map(({ wave, key, durationMs, cost, rounds: roundCount }, index) => {
    const { id, role, state } = keptTasks.get(`${wave}/${key}`)!;
    const time: TaskTime = times[index]!;
    // `tasksOf` leaves out the pending ones.
    return { ...time, task: id, role, state: state as State, durationMs, cost, roundCount };
  });
}

function agentRows(finished: readonly FinishedWave[], facts: RunFacts): FiguresAgentRow[] {
  const coveredWaves = new Set(facts.coveredWaves);
  const launches = Map.groupBy(facts.launches, ({ wave, agent }) => `${wave}/${agent}`);
  return finished.flatMap(({ fold: { id: wave, kept } }) => {
    const runs = new Map(kept.runs.map((run) => [run.id, run]));
    return kept.table.rows.map((row) => {
      const { task, started } = runs.get(row.id)!;
      const ownLaunches = coveredWaves.has(wave) ? (launches.get(`${wave}/${row.id}`) ?? []) : null;
      return { wave, agent: row.id, task, startedAt: started, ...agentFigures(row), ...launchFigures(ownLaunches) };
    });
  });
}

function agentFigures({ id: _id, name: _name, figures, reviewer, ...row }: WaveTableRow): Omit<FiguresAgentRow, "wave" | "agent" | "task" | "startedAt" | "launches" | "launchChars"> {
  return {
    ...row,
    figures: figures === null ? null : { ...figures, tools: Object.entries(figures.tools).map(([tool, use]) => ({ tool, ...use })) },
    ...(reviewer === undefined ? {} : { reviewer: { ...reviewer, findings: entriesOf(reviewer.findings).map(([severity, count]) => ({ severity, count })) } }),
  };
}

/** `launches` null: the wave is not covered. */
function launchFigures(launches: readonly LaunchFact[] | null): Pick<FiguresAgentRow, "launches" | "launchChars"> {
  if (launches === null) return { launches: null, launchChars: null };
  const { chars } = launchComposition(launches);
  return { launches: launches.length, launchChars: entriesOf(chars).map(([part, partChars]) => ({ part, chars: partChars })) };
}

function reviewRows({ id: wave, taskReviews, reviews }: EndedFold): FiguresReviewRow[] {
  return [...taskReviews.map((review) => reviewRow(wave, review.taskId, review)), ...reviews.map((review) => reviewRow(wave, null, review))];
}

function reviewRow(wave: string, task: string | null, review: JudgedReview): FiguresReviewRow {
  const { at, round, scope, verdict, status, sessionId, agent, usage, wallMs } = review;
  const { tier, model, thinking } = agent;
  return { id: factId([wave, task, at, round]), wave, task, at, round, scope: scope ?? null, verdict, status, session: sessionId, tier, model, thinking, findings: severityCounts(newFindings(review)), usage, wallMs };
}

/** One entry per severity that occurs. */
function severityCounts(findings: JudgedReview["findings"]): SeverityCount[] {
  return [...Map.groupBy(findings, ({ severity }) => severity)].map(([severity, ofSeverity]) => ({ severity, count: ofSeverity.length }));
}

/** `taskIds`: by `<wave>/<key>`; a gate fact names a wave's task by its key. */
function gateRow(gate: GateFact, taskIds: ReadonlyMap<string, string>): FiguresGateRow {
  const { kind, wave, plan, task, queuedAt, startedAt, endedAt, steps, tests, merges = null } = gate;
  const machine = gate.machine ?? null;
  return {
    id: factId([machine, kind, wave, plan, task, queuedAt, startedAt, endedAt]),
    kind,
    machine,
    wave,
    plan,
    task: taskIds.get(`${wave}/${task}`) ?? task,
    queuedAt,
    startedAt,
    endedAt,
    ...gateDurations(gate),
    outcome: outcomeOf(gate),
    steps,
    tests,
    merges,
  };
}

function outcomeOf(gate: GateFact): FiguresGateRow["outcome"] {
  if (gate.passed) return "passed";
  return isFailedCheck(gate) ? "failed" : "aborted";
}

/** Names a recorded fact by `recorded`, values of it alone. A change here gives every stored row a second copy. */
function factId(recorded: readonly (string | number | null)[]): string {
  return createHash("sha256").update(JSON.stringify(recorded)).digest("hex").slice(0, 32);
}

/** `Object.entries` with the keys' type, absent keys left out. */
function entriesOf<Key extends string, Value>(record: Partial<Record<Key, Value>>): [Key, Value][] {
  return Object.entries(record) as [Key, Value][];
}
