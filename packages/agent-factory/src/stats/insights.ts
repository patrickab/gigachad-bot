/**
 * The `insights` answer (contract insights-answer): what the waves' tables hold, aggregated per role, per task and per
 * landed plan, with five-number summaries and outliers, over every final wave (scope all) or one wave.
 * - `insightsOf` is the pure core over plain per-wave inputs (the answer sample is built through it); `insights` the
 *   reading shell: a final wave reads its kept record, any other wave is computed now from its look and table
 * - Scope all reads only waves with a kept record: no session file is read, which keeps it fast over the whole history
 * - The shell reads the run facts once and the tool-failure logs scoped (contract insights-sections); each section is
 *   one pure function of an `insights-*.ts` file
 * - `split` compares the merged waves before and after a time or a release, over all waves alone
 * - `from` and `to` bound the `machine` section alone; the shell reads the machine samples of exactly that window
 * - Dollars and ms, unrounded; null means unknown, never 0
 */
import { ANSWER_VERSIONS, type AgentRun, type AgentType, type FiveNumbers, type InputTokens, type InsightLane, type InsightOutlier, type Insights, type InsightTask, type OutputTokens, type RoleInsight, type TrendPoint, type WaveReview, type WaveTable, type WaveTableRow } from "../answers.ts";
import { CHARS_PER_TOKEN } from "../agents/agent-contexts.ts";
import { cost, fiveNumbers, known, sumKnown, type TaskFact } from "../agents/metrics.ts";
import { sumFigures } from "../agents/session-figures.ts";
import { readRunFacts, type RunFacts, type TimeWindow } from "../base/run-facts.ts";
import { FactoryError } from "../base/util.ts";
import { readPlanState } from "../plan/plan-state.ts";
import { waveFinal, type EndedFold, type WaveFile, type WaveFold } from "../wave/wave-record.ts";
import { findWave, listWaves } from "../wave/wave-store.ts";
import { computeWaveTable } from "../wave/wave-table.ts";
import { lookWave, type WaveLook } from "../wave/wave-views.ts";
import { comparisonOf, measuresOf } from "./insights-comparison.ts";
import { errorsOf, failuresOf, probesOf } from "./insights-errors.ts";
import { handOversOf } from "./insights-hand-overs.ts";
import { machineInsightOf } from "./insights-machine.ts";
import { contextOf, folderWaitsOf, overheadOf, parallelismOf, toolInputOf, waitingOf } from "./insights-roles.ts";
import { runtimeOf } from "./insights-runtime.ts";
import { roundsOf, specificationsOf } from "./insights-specs.ts";
import { restsOf, standstillsOf, type WaveRests } from "./insights-standstills.ts";
import { summaryOf } from "./insights-summary.ts";
import { taskTimesOf } from "./insights-task-times.ts";
import { readToolFailures, type ToolFailure } from "../agents/tool-failures.ts";

/** The same note as a wave table's, for a scope without a table. */
const ESTIMATED = `Estimated: tool argument and result tokens (tool_*_out_tokens, tool_*_in_tokens, output toolArguments and text) are characters divided by ${CHARS_PER_TOKEN}.`;
const OUTLIER_IQR_FACTOR = 1.5;
const ALL_WAVES_WINDOW_MS = 7 * 24 * 60 * 60 * 1000;
const NO_INPUT: InputTokens = { total: 0, cacheRead: 0, cacheWrite: 0, uncached: 0 };
const NO_OUTPUT: OutputTokens = { total: 0, reasoning: 0, toolArguments: 0, text: 0 };

/** One wave as the core reads it. `began`/`ended` ISO, `ended` null while it runs; `titles`: its tasks' titles by key. */
export type InsightWave = {
  id: string;
  tag: string;
  plan: string;
  began: string;
  ended: string | null;
  table: WaveTable;
  runs: readonly Pick<AgentRun, "id" | "type" | "task" | "started" | "time" | "usage">[];
  tasks: readonly Pick<TaskFact, "key" | "id" | "state" | "time">[];
  titles: Readonly<Record<string, string>>;
  specifications: readonly string[];
  /** ISO; null unless merged. */
  mergedAt: string | null;
  /** Its waits for earlier waves, before its start and before its merge: `ms` the ended ones, `since` the start of an open one. */
  queued: WaveFold["mergeHold"];
  mergeHold: WaveFold["mergeHold"];
  /** Of its tasks and of the wave itself. */
  reviews: readonly Pick<WaveReview, "scope" | "usage" | "wallMs">[];
  /** From its log. */
  rests: WaveRests;
};
/** A landed plan store and when it landed (ISO). */
export type PlanLanding = { plan: string; landedAt: string };
/**
 * `at`: ISO, now; a live wave's wall time runs to it. `facts`: the scope's run facts; `failures`: the scope's
 * tool-failure entries, null when no log covers the scope; `window`: of the `machine` section, its samples in `facts`;
 * `split`: the time or release (`comparisonOf`) that divides the waves; `facts` then holds the launches of all waves.
 */
export type InsightsInput = { at: string; facts: RunFacts; window: TimeWindow; failures: readonly ToolFailure[] | null } & ({ scope: "all"; waves: readonly InsightWave[]; landings: readonly PlanLanding[]; split?: string } | { scope: "wave"; wave: InsightWave });

/** A table row with the wave it belongs to. */
type ScopedRow = { row: WaveTableRow; wave: string; tag: string };
/** A wave's tasks that left `pending`, and which of them are done. */
type WaveTasks = { wave: InsightWave; tasks: InsightTask[]; done: InsightTask[] };

/** The `Insights` of `input`'s waves. */
export function insightsOf(input: InsightsInput): Insights {
  const { at, facts } = input;
  const waves = input.scope === "wave" ? [input.wave] : input.waves;
  const covered = new Set(facts.coveredWaves);
  const rows = waves.flatMap(scopedRows);
  const waveTasks = waves.map(tasksOf);
  const tasks = waveTasks.flatMap((part) => part.tasks);
  const taskTimes = taskTimesOf(tasks, waves, facts);
  const measures = measuresOf(waves, facts, at);
  const split = input.scope === "all" ? input.split : undefined;
  return {
    version: ANSWER_VERSIONS.insights,
    scope: input.scope === "wave" ? { kind: "wave", wave: input.wave.id, tag: input.wave.tag, plan: input.wave.plan } : { kind: "all" },
    at,
    waves: waves.length,
    estimated: waves[0]?.table.estimated ?? ESTIMATED,
    totals: { cost: rowsCost(rows), wallMs: sumKnown(waves.map((wave) => wallMs(wave, at))), tasks: tasks.length, cacheShare: cacheShare(rows) },
    tasks,
    roles: rolesOf(rows),
    taskBox: { durationMs: fiveNumbers(known(tasks.map((task) => task.durationMs))), cost: fiveNumbers(known(tasks.map((task) => task.cost))) },
    lanes: input.scope === "wave" ? lanesOf(input.wave) : null,
    trend: input.scope === "all" ? trendOf(waveTasks, input.landings) : null,
    facts: { covered: waves.filter((wave) => covered.has(wave.id)).map((wave) => wave.id), uncovered: waves.filter((wave) => !covered.has(wave.id)).map((wave) => wave.id) },
    context: contextOf(waves, facts),
    runtime: runtimeOf(waves, facts, at, input.scope),
    toolInput: toolInputOf(waves),
    overhead: overheadOf(waves),
    parallelism: parallelismOf(waves, at),
    failures: failuresOf(input.failures),
    probes: probesOf(input.failures),
    waiting: waitingOf(waves),
    folderWaits: folderWaitsOf(waves, facts),
    errors: errorsOf(waves, facts, input.scope),
    specifications: input.scope === "all" ? specificationsOf(waves, facts) : null,
    machine: machineInsightOf(waves, facts, input.window),
    taskTimes,
    summary: input.scope === "all" ? summaryOf(waves, tasks, taskTimes, input.failures ?? [], at) : null,
    measures,
    comparison: split === undefined ? null : comparisonOf(measures, facts, split),
    standstills: standstillsOf(waves, facts, at),
    handOvers: handOversOf(waves, facts, input.scope),
  };
}

/**
 * The `insights` answer: every final wave with a kept record, or the wave `wave` (an id or its prefix; `not_found` when
 * none). `from` and `to` as `machineWindow` takes them, `split` as `comparisonOf` does, never with `wave`.
 */
export async function insights({ wave, split, ...asked }: { wave?: string; split?: string } & Partial<TimeWindow>): Promise<Insights> {
  if (wave !== undefined && split !== undefined) throw new FactoryError("invalid", "insights: split compares all waves, it does not go together with wave");
  const at = new Date().toISOString();
  if (wave !== undefined) {
    const file = await findWave(wave);
    const insightWave = await insightWaveOf(file);
    const window = machineWindow(asked, at, insightWave);
    const facts = await readRunFacts({ wave: insightWave.id }, { samples: window });
    return insightsOf({ scope: "wave", wave: insightWave, at, facts, window, failures: await waveFailures(insightWave, facts) });
  }
  const window = machineWindow(asked, at, null);
  const files = await listWaves({ scope: "all" });
  const kept = files.filter(isKeptWave);
  const waves = await Promise.all(kept.map((file) => insightWaveOf(file)));
  const [landings, facts, failures] = await Promise.all([landingsOf(waves), readRunFacts("all", { samples: window }), plansFailures(waves)]);
  return insightsOf({ scope: "all", waves, landings, split, at, facts, window, failures });
}

/** Whether the wave counts over all waves: it ended and its record was kept. */
export function isKeptWave(file: WaveFile): file is WaveFile & { fold: EndedFold } {
  return file.fold.kept !== undefined;
}

/** The asked window; by default a wave's start to its end or now, over all waves (`wave` null) the 7 days up to now. */
function machineWindow(asked: Partial<TimeWindow>, now: string, wave: InsightWave | null): TimeWindow {
  const to = asked.to === undefined ? (wave?.ended ?? now) : isoTime("insights: to", asked.to);
  const defaultFrom = wave?.began ?? new Date(Date.parse(to) - ALL_WAVES_WINDOW_MS).toISOString();
  const from = asked.from === undefined ? defaultFrom : isoTime("insights: from", asked.from);
  if (Date.parse(from) > Date.parse(to)) throw new FactoryError("invalid", `insights: from (${from}) is after to (${to})`);
  return { from, to };
}

/** `value` in the one format the facts' times have, so both compare as text. */
export function isoTime(name: string, value: string): string {
  const time = new Date(value);
  if (Number.isNaN(time.getTime())) throw new FactoryError("invalid", `${name} must be an ISO time, got "${value}"`);
  return time.toISOString();
}

/** The entries of the wave's plan log made by one of its launched sessions; null for a wave that predates the run facts. */
async function waveFailures(wave: InsightWave, facts: RunFacts): Promise<ToolFailure[] | null> {
  if (!facts.coveredWaves.includes(wave.id)) return null;
  const sessions = new Set(facts.launches.filter((launch) => launch.wave === wave.id).map((launch) => launch.session));
  const failures = await readToolFailures(wave.plan === "" ? null : wave.plan);
  return failures.filter((failure) => sessions.has(failure.agent));
}

/** Every entry of the logs of the waves' plan stores; null when no wave has a plan. */
async function plansFailures(waves: readonly InsightWave[]): Promise<ToolFailure[] | null> {
  const plans = [...new Set(waves.map((wave) => wave.plan))].filter((plan) => plan !== "");
  if (plans.length === 0) return null;
  const logs = await Promise.all(plans.map(readToolFailures));
  return logs.flat();
}

/** The wave from its kept record, else computed now from `look` (read here when the caller has none). */
export async function insightWaveOf(file: WaveFile, look?: WaveLook): Promise<InsightWave> {
  const { fold } = file;
  const { began, ended, table, runs, tasks, isAtRest } = fold.kept === undefined ? await liveFigures(look ?? (await lookWave(fold.id))) : { ...fold.kept, isAtRest: true };
  const titles = Object.fromEntries(fold.tasks.map((task) => [task.key, task.title]));
  return {
    id: fold.id,
    tag: fold.tag,
    plan: fold.plan ?? "",
    began,
    ended,
    table,
    runs,
    tasks,
    titles,
    specifications: fold.specifications ?? [],
    mergedAt: fold.stage === "merged" ? (fold.merge?.at ?? null) : null,
    queued: { ms: fold.spent.ms.queued ?? 0, since: fold.stage === "queued" ? fold.spent.since : null },
    mergeHold: fold.mergeHold,
    reviews: [...fold.taskReviews, ...fold.reviews],
    rests: restsOf(file, isAtRest),
  };
}

/** What a kept record would hold, computed now; the start of a wave not yet started is its declaration. */
async function liveFigures(look: WaveLook): Promise<Pick<InsightWave, "began" | "ended" | "table" | "runs" | "tasks"> & Pick<WaveRests, "isAtRest">> {
  const table = await computeWaveTable(look);
  const { stage, standstill = null, interrupted, createdAt, tasks } = look.view;
  const isAtRest = waveFinal(stage) || stage === "blocked" || interrupted || standstill !== null;
  return { began: look.began ?? createdAt, ended: look.ended, table, runs: look.runs, tasks, isAtRest };
}

/** The landings of the landed plan stores among `waves`' plans. */
async function landingsOf(waves: readonly InsightWave[]): Promise<PlanLanding[]> {
  const plans = [...new Set(waves.map((wave) => wave.plan))].filter((plan) => plan !== "");
  const states = await Promise.all(plans.map(readPlanState));
  return states.flatMap((state) => (state?.landed ? [{ plan: state.plan, landedAt: state.landed.at }] : []));
}

function scopedRows(wave: InsightWave): ScopedRow[] {
  return wave.table.rows.map((row) => ({ row, wave: wave.id, tag: wave.tag }));
}

function wallMs(wave: InsightWave, now: string): number {
  return Date.parse(wave.ended ?? now) - Date.parse(wave.began);
}

/** The wave's tasks that left `pending`. */
export function tasksOf(wave: InsightWave): WaveTasks {
  const started = wave.tasks.filter((task) => task.state !== "pending");
  const tasks = started.map((task) => taskInsight(wave, task));
  const done = started.flatMap((task, index) => (task.state === "done" ? [tasks[index]] : []));
  return { wave, tasks, done };
}

/** The task's cost over its own runs (its agent and its scouts), its rounds from its coder or documenter row. */
function taskInsight(wave: InsightWave, task: InsightWave["tasks"][number]): InsightTask {
  const ownRuns = wave.runs.filter((run) => run.task === task.id);
  return { wave: wave.id, key: task.key, title: wave.titles[task.key] ?? task.key, durationMs: task.time, cost: cost(ownRuns), rounds: roundsOf(wave, task.id) };
}

function rowsCost(rows: readonly ScopedRow[]): number | null {
  return sumKnown(rows.map(({ row }) => row.cost));
}

/** Cache reads over every input token of the rows; null without input tokens. */
function cacheShare(rows: readonly ScopedRow[]): number | null {
  const inputs = rows.flatMap(({ row }) => (row.figures === null ? [] : [row.figures.input]));
  const cacheRead = inputs.reduce((sum, input) => sum + input.cacheRead, 0);
  const allInput = inputs.reduce((sum, input) => sum + input.uncached + input.cacheRead + input.cacheWrite, 0);
  return allInput === 0 ? null : cacheRead / allInput;
}

/** Per role, in the order of its first row. */
function rolesOf(rows: readonly ScopedRow[]): Partial<Record<AgentType, RoleInsight>> {
  const roles = [...new Set(rows.map(({ row }) => row.role))];
  return Object.fromEntries(roles.map((role) => [role, roleInsight(rows.filter(({ row }) => row.role === role))]));
}

function roleInsight(rows: readonly ScopedRow[]): RoleInsight {
  const figures = sumFigures(rows.flatMap(({ row }) => (row.figures === null ? [] : [row.figures])));
  const wallMsOf = (row: WaveTableRow) => row.wallMs;
  const outputOf = (row: WaveTableRow) => row.figures?.output.total ?? null;
  const wallMsBox = fiveNumbers(known(rows.map(({ row }) => row.wallMs)));
  const outputBox = fiveNumbers(known(rows.map(({ row }) => outputOf(row))));
  const input = figures?.input ?? NO_INPUT;
  const output = figures?.output ?? NO_OUTPUT;
  return {
    agents: rows.length,
    input,
    output,
    tokensByKind: { uncached: input.uncached, cacheRead: input.cacheRead, cacheWrite: input.cacheWrite, output: output.total, reasoning: output.reasoning },
    cost: rowsCost(rows),
    wallMs: { sum: sumKnown(rows.map(({ row }) => row.wallMs)), median: wallMsBox?.median ?? null },
    turns: figures?.turns ?? 0,
    failedCalls: figures?.failedCalls ?? 0,
    probes: figures?.probes ?? 0,
    box: { cost: fiveNumbers(known(rows.map(({ row }) => row.cost))), wallMs: wallMsBox, output: outputBox },
    outliers: [...outliersOf(rows, "wallMs", wallMsOf, wallMsBox), ...outliersOf(rows, "output", outputOf, outputBox)],
  };
}

/** The rows whose value is strictly above the box's Q3 + 1.5 × IQR. */
function outliersOf(rows: readonly ScopedRow[], metric: InsightOutlier["metric"], metricOf: (row: WaveTableRow) => number | null, box: FiveNumbers | null): InsightOutlier[] {
  if (box === null) return [];
  const threshold = box.q3 + OUTLIER_IQR_FACTOR * (box.q3 - box.q1);
  return rows.flatMap(({ row, wave, tag }) => {
    const value = metricOf(row);
    const isOutlier = value !== null && value > threshold;
    return isOutlier ? [{ metric, agent: row.id, wave, tag, value, roleMedian: box.median, threshold }] : [];
  });
}

/** The wave's runs, oldest first, in ms since it began; a run without a table row is named by its handle. */
function lanesOf(wave: InsightWave): InsightLane[] {
  const began = Date.parse(wave.began);
  const runs = wave.runs.toSorted((first, second) => first.started.localeCompare(second.started));
  return runs.map((run) => {
    const startMs = Date.parse(run.started) - began;
    const name = wave.table.rows.find((row) => row.id === run.id)?.name ?? run.id;
    return { agent: run.id, role: run.type, name, startMs, endMs: run.time === null ? null : startMs + run.time };
  });
}

/** One point per landed plan, in landing order, over its waves in scope and their done tasks. */
function trendOf(waveTasks: readonly WaveTasks[], landings: readonly PlanLanding[]): TrendPoint[] {
  const inLandingOrder = landings.toSorted((first, second) => first.landedAt.localeCompare(second.landedAt));
  return inLandingOrder.map(({ plan, landedAt }) => {
    const planParts = waveTasks.filter((part) => part.wave.plan === plan);
    const rows = planParts.flatMap((part) => scopedRows(part.wave));
    const done = planParts.flatMap((part) => part.done);
    const perTask = (total: number | null) => (done.length === 0 || total === null ? null : total / done.length);
    return {
      plan,
      landedAt,
      tasks: done.length,
      costPerTask: perTask(rowsCost(rows)),
      durationPerTask: perTask(sumKnown(done.map((task) => task.durationMs))),
      cacheShare: cacheShare(rows),
      roundsPerTask: perTask(done.reduce((sum, task) => sum + task.rounds, 0)),
    };
  });
}
