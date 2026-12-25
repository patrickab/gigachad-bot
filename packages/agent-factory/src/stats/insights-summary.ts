/**
 * The `summary` section of the `insights` answer: what stands out in the recent waves, said in words by fixed rules.
 * - Compares the waves begun in the last `RECENT_DAYS` with those of the `BASELINE_DAYS` before; a rule speaks only above
 *   its threshold and with enough tasks on every side it compares, so a quiet week has no findings
 * - A finding states figures and their comparison, never a cause: waves differ in the work they hold
 * - What only newer waves record (where a task's time went, a round's cost) says over how many tasks it holds
 * - Problems first, then notes, then improvements; within each in the order of `RULES`: money, time, rework
 * - Pure: the shell (`insights.ts`) reads the waves
 */
import type { AgentType, InsightDay, InsightFinding, InsightSummary, InsightTask, RoundTrigger, SummaryWave, TaskTime } from "../answers.ts";
import { fiveNumbers, known, sumKnown } from "../agents/metrics.ts";
import { isProbe } from "../agents/session-figures.ts";
import { plural } from "../base/util.ts";
import type { InsightWave } from "./insights.ts";
import type { ToolFailure } from "../agents/tool-failures.ts";

const DAY_MS = 24 * 60 * 60 * 1000;
const MINUTE_MS = 60 * 1000;
const RECENT_DAYS = 7;
const BASELINE_DAYS = 28;
/** The least a span or a compared group must hold. */
const MIN_TASKS = 20;
const MIN_WAVES = 5;
/** The least relative change of a figure that is a finding. */
const MIN_CHANGE = 0.25;
/** The least share of tasks sent back for one cause, in the span where it is higher. */
const MIN_SENT_BACK_SHARE = 0.1;
const MIN_QUEUED_SHARE = 0.25;
/** The least factor between two models' cost per task. */
const MIN_MODEL_FACTOR = 1.5;
/** Failed calls per agent worth naming, and their least factor over the baseline. */
const MIN_FAILED_PER_AGENT = 1;
const MIN_FAILED_FACTOR = 2;
/** A smaller wave's cost per task says little: its orchestration is spread over too few tasks. */
const MIN_OUTLIER_TASKS = 3;
const OUTLIER_IQR_FACTOR = 1.5;
const SHOWN_WAVES = 3;
const SHOWN_COSTLIEST = 5;

/** Roles with one agent per wave: a wave's cost of the role is its one model's. Coders' models follow a task's difficulty. */
const MODEL_COMPARED_ROLES: readonly AgentType[] = ["orchestrator", "reviewer"];
/** What sends a task back, in the findings and the daily trend; a `message` opens a round without rejecting the one before. */
const SENT_BACK_CAUSES: Partial<Record<RoundTrigger, string>> = {
  map: "to update the repository map",
  gates: "by failed checks",
  review: "by the reviewer",
  tests: "for missing tests",
  conflict: "by a merge conflict",
  retry: "for a retry",
  protected: "for changing protected files",
};
const TONE_ORDER: readonly InsightFinding["tone"][] = ["worse", "note", "better"];

type SummaryTask = InsightTask & { time: TaskTime };
/** A wave with its started tasks and how many of them merged. */
type SummaryWaveFacts = { wave: InsightWave; tasks: SummaryTask[]; merged: number };
/** `failures`: the failed tool calls logged in the span, without probes. */
type Span = { waves: SummaryWaveFacts[]; merged: number; failures: readonly ToolFailure[] };
type Rule = (recent: Span, baseline: Span) => InsightFinding[];

/** `tasks` and `taskTimes`: the answer's, one per started task of `waves` in the same order; `failures`: every logged one. */
export function summaryOf(waves: readonly InsightWave[], tasks: readonly InsightTask[], taskTimes: readonly TaskTime[], failures: readonly ToolFailure[], at: string): InsightSummary {
  const from = new Date(Date.parse(at) - RECENT_DAYS * DAY_MS).toISOString();
  const baselineFrom = new Date(Date.parse(from) - BASELINE_DAYS * DAY_MS).toISOString();
  const tasksByWave = Map.groupBy(tasks.map((task, index) => ({ ...task, time: taskTimes[index] })), (task) => task.wave);
  const shown = waves
    .filter((wave) => wave.began >= baselineFrom)
    .map((wave) => ({ wave, tasks: tasksByWave.get(wave.id) ?? [], merged: wave.tasks.filter((task) => task.state === "done").length }));
  const recent = spanOf(shown.filter(({ wave }) => wave.began >= from), failures.filter((failure) => failure.at >= from && !isProbe(failure.tool, failure.error)));
  const baseline = spanOf(shown.filter(({ wave }) => wave.began < from));
  const isTooSmall = !isLargeEnough(recent);
  const findings = isTooSmall ? [] : RULES.flatMap((rule) => rule(recent, baseline));
  return {
    from,
    baselineFrom,
    recentTasks: recent.merged,
    baselineTasks: baseline.merged,
    isTooSmall,
    isBaselineTooSmall: !isLargeEnough(baseline),
    findings: findings.toSorted((first, second) => TONE_ORDER.indexOf(first.tone) - TONE_ORDER.indexOf(second.tone)),
    days: daysOf(shown),
    costliest: costliestOf(recent),
  };
}

const spanOf = (waves: SummaryWaveFacts[], failures: readonly ToolFailure[] = []): Span => ({ waves, failures, merged: waves.reduce((sum, { merged }) => sum + merged, 0) });
const isLargeEnough = ({ waves, merged }: Span): boolean => waves.length >= MIN_WAVES && merged >= MIN_TASKS;
const tasksOf = ({ waves }: Span): SummaryTask[] => waves.flatMap(({ tasks }) => tasks);

// Figures

/** Null when unknown; a role that did not run in a wave of known cost cost 0. */
function waveCost({ wave }: SummaryWaveFacts, role?: AgentType): number | null {
  const rows = wave.table.rows.filter((row) => role === undefined || row.role === role);
  if (rows.length === 0 && wave.table.rows.length > 0) return 0;
  return sumKnown(rows.map((row) => row.cost));
}

/** Over the waves whose cost is known; null when none is. */
function costPerTask({ waves }: Span, role?: AgentType): number | null {
  const priced = waves.flatMap((facts) => {
    const cost = waveCost(facts, role);
    return cost === null ? [] : [{ cost, merged: facts.merged }];
  });
  const merged = priced.reduce((sum, wave) => sum + wave.merged, 0);
  return merged === 0 ? null : priced.reduce((sum, wave) => sum + wave.cost, 0) / merged;
}

const rolesOf = (waves: readonly SummaryWaveFacts[]): AgentType[] => [...new Set(waves.flatMap(({ wave }) => wave.table.rows.map((row) => row.role)))];
const medianTaskMs = (tasks: readonly SummaryTask[]): number | null => fiveNumbers(known(tasks.map((task) => task.durationMs)))?.median ?? null;
const withRounds = (tasks: readonly SummaryTask[]): SummaryTask[] => tasks.filter((task) => task.time.rounds.length > 0);
const isSentBack = (task: SummaryTask): boolean => task.time.rounds.some((round) => SENT_BACK_CAUSES[round.cause] !== undefined);
const isSentBackFor = (task: SummaryTask, cause: RoundTrigger): boolean => task.time.rounds.some((round) => round.cause === cause);
const share = (part: number, whole: number): number => (whole === 0 ? 0 : part / whole);

// Rules

/** Dollars per merged task, and the roles that moved it. */
function costRule(recent: Span, baseline: Span): InsightFinding[] {
  if (!isLargeEnough(baseline)) return [];
  const now = costPerTask(recent);
  const before = costPerTask(baseline);
  if (now === null || before === null || before === 0 || !isNotable(now, before)) return [];
  const sign = Math.sign(now - before);
  const moved = rolesOf([...recent.waves, ...baseline.waves])
    .flatMap((role) => {
      const roleNow = costPerTask(recent, role);
      const roleBefore = costPerTask(baseline, role);
      return roleNow === null || roleBefore === null ? [] : [{ role, change: roleNow - roleBefore }];
    })
    .filter(({ change }) => change * sign >= 0.01)
    .toSorted((first, second) => (second.change - first.change) * sign);
  const movedText = moved.slice(0, SHOWN_WAVES).map(({ role, change }) => `${role} ${change > 0 ? "+" : "-"}${dollars(Math.abs(change))}`);
  return [{
    key: "costPerTask",
    tone: now > before ? "worse" : "better",
    title: `A merged task costs ${dollars(now)}, ${changeText(now, before)}`,
    detail: `Before: ${dollars(before)}.${movedText.length === 0 ? "" : ` Moved most by: ${movedText.join(", ")}.`}`,
    waves: topWaves(recent, (wave) => waveCost(wave) ?? 0, dollars),
  }];
}

/** The median time of a task from its start to its end. */
function taskTimeRule(recent: Span, baseline: Span): InsightFinding[] {
  const now = medianTaskMs(tasksOf(recent));
  const before = medianTaskMs(tasksOf(baseline));
  if (now === null || before === null || !isLargeEnough(baseline) || !isNotable(now, before)) return [];
  return [{
    key: "taskTime",
    tone: now > before ? "worse" : "better",
    title: `A typical task takes ${minutes(now)}, ${changeText(now, before, "long")}`,
    detail: `Before: ${minutes(before)}. Medians, waiting included.`,
    waves: topWaves(recent, ({ tasks }) => (tasks.length < MIN_OUTLIER_TASKS ? 0 : (medianTaskMs(tasks) ?? 0)), minutes),
  }];
}

/** How much of the tasks' time was waiting for a folder, a check or cores. */
function queueRule(recent: Span): InsightFinding[] {
  const measured = tasksOf(recent).filter(({ time }) => time.modelMs !== null && time.testsMs !== null);
  if (measured.length < MIN_TASKS) return [];
  const sumOf = (part: "queuedMs" | "modelMs" | "toolsMs" | "testsMs" | "reviewMs") => measured.reduce((sum, { time }) => sum + (time[part] ?? 0), 0);
  const queued = sumOf("queuedMs");
  const total = queued + sumOf("modelMs") + sumOf("toolsMs") + sumOf("testsMs") + sumOf("reviewMs");
  const queuedShare = share(queued, total);
  if (queuedShare < MIN_QUEUED_SHARE) return [];
  const isMeasured = new Set(measured);
  const waveQueued = ({ tasks }: SummaryWaveFacts) => tasks.filter((task) => isMeasured.has(task)).reduce((sum, { time }) => sum + (time.queuedMs ?? 0), 0);
  return [{
    key: "queued",
    tone: "note",
    title: `Waiting for a folder, a check or cores is ${percent(queuedShare)} of the time recorded in tasks`,
    detail: `Model ${percent(share(sumOf("modelMs"), total))}, tools ${percent(share(sumOf("toolsMs"), total))}, tests ${percent(share(sumOf("testsMs"), total))}. Parts that overlap count in each. Measured for ${measured.length} of ${tasksOf(recent).length} tasks.`,
    waves: topWaves(recent, waveQueued, minutes),
  }];
}

/** Per cause, how many tasks needed another round for it. */
function sentBackRule(recent: Span, baseline: Span): InsightFinding[] {
  const recentTasks = withRounds(tasksOf(recent));
  const baselineTasks = withRounds(tasksOf(baseline));
  if (recentTasks.length < MIN_TASKS || baselineTasks.length < MIN_TASKS) return [];
  const causes = Object.entries(SENT_BACK_CAUSES) as [RoundTrigger, string][];
  return causes.flatMap(([cause, reason]) => {
    const sentBack = recentTasks.filter((task) => isSentBackFor(task, cause));
    const now = share(sentBack.length, recentTasks.length);
    const before = share(baselineTasks.filter((task) => isSentBackFor(task, cause)).length, baselineTasks.length);
    if (Math.max(now, before) < MIN_SENT_BACK_SHARE || !isNotable(now, before)) return [];
    const costs = known(sentBack.flatMap((task) => task.time.rounds.filter((round) => round.cause === cause).map((round) => round.cost)));
    const costText = costs.length === 0 ? "" : ` ${costs.length} of these rounds have a recorded cost: ${dollars(sumKnown(costs) ?? 0)}.`;
    return [{
      key: `sentBack:${cause}`,
      tone: now > before ? ("worse" as const) : ("better" as const),
      title: `${percent(now)} of tasks were sent back ${reason}`,
      detail: `Before: ${percent(before)}.${costText}`,
      waves: topWaves(recent, ({ tasks }) => tasks.filter((task) => isSentBackFor(task, cause)).length, (count) => plural(count, "task")),
    }];
  });
}

/** The dearest against the cheapest model of a role, over the recent waves that used one model for it. */
function modelRule(recent: Span): InsightFinding[] {
  return MODEL_COMPARED_ROLES.flatMap((role) => {
    const byModel = Map.groupBy(recent.waves, ({ wave }) => {
      const models = new Set(wave.table.rows.filter((row) => row.role === role).map((row) => row.model));
      return models.size === 1 ? [...models][0] : null;
    });
    const models = [...byModel]
      .flatMap(([model, waves]) => (model === null || !isLargeEnough(spanOf(waves)) ? [] : [{ model: model.split("/").at(-1)!, span: spanOf(waves) }]))
      .flatMap(({ model, span }) => {
        const cost = costPerTask(span, role);
        return cost === null ? [] : [{ model, span, cost }];
      })
      .toSorted((first, second) => second.cost - first.cost);
    const dearest = models[0];
    const cheapest = models.at(-1);
    if (dearest === undefined || cheapest === undefined || cheapest.cost === 0 || dearest.cost / cheapest.cost < MIN_MODEL_FACTOR) return [];
    return [{
      key: `model:${role}`,
      tone: "note" as const,
      title: `The ${role} costs ${dollars(dearest.cost)} per task on ${dearest.model}, ${dollars(cheapest.cost)} on ${cheapest.model}`,
      detail: `Over ${dearest.span.merged} and ${cheapest.span.merged} merged tasks of different waves, so part of the gap may be the work itself.`,
      waves: topWaves(dearest.span, (wave) => waveCost(wave, role) ?? 0, dollars),
    }];
  });
}

/** Failed tool calls per agent of a role. */
function failedCallsRule(recent: Span, baseline: Span): InsightFinding[] {
  const failedOf = ({ waves }: Span, role: AgentType) => {
    const counts = known(waves.flatMap(({ wave }) => wave.table.rows.filter((row) => row.role === role).map((row) => row.figures?.failedCalls ?? null)));
    return { agents: counts.length, perAgent: share(sumKnown(counts) ?? 0, counts.length) };
  };
  return rolesOf(recent.waves).flatMap((role) => {
    const now = failedOf(recent, role);
    const before = failedOf(baseline, role);
    if (now.agents < MIN_TASKS || before.agents < MIN_TASKS) return [];
    if (now.perAgent < MIN_FAILED_PER_AGENT || now.perAgent < before.perAgent * MIN_FAILED_FACTOR) return [];
    const waveFailed = ({ wave }: SummaryWaveFacts) => sumKnown(wave.table.rows.filter((row) => row.role === role).map((row) => row.figures?.failedCalls ?? null)) ?? 0;
    return [{
      key: `failedCalls:${role}`,
      tone: "worse" as const,
      title: `${now.perAgent.toFixed(1)} tool calls fail per ${role}`,
      detail: `Before: ${before.perAgent.toFixed(1)}.${failingTools(recent, role)}`,
      waves: topWaves(recent, waveFailed, (count) => `${count} failed`),
    }];
  });
}

/** The tools behind a role's failed calls, most failures first; empty when no log names one. */
function failingTools({ failures }: Span, role: AgentType): string {
  const byTool = Map.groupBy(failures.filter((failure) => failure.role === role), (failure) => failure.tool);
  const counts = [...byTool].map(([tool, ofTool]) => ({ tool, count: ofTool.length })).toSorted((first, second) => second.count - first.count);
  if (counts.length === 0) return "";
  return ` Most of them: ${counts.slice(0, SHOWN_WAVES).map(({ tool, count }) => `${tool} ${count}`).join(", ")}.`;
}

const RULES: readonly Rule[] = [costRule, modelRule, taskTimeRule, queueRule, sentBackRule, failedCallsRule];

/** The recent waves with the highest figure, those at 0 left out. */
function topWaves({ waves }: Span, figureOf: (wave: SummaryWaveFacts) => number, format: (figure: number) => string): SummaryWave[] {
  return waves
    .map((facts) => ({ wave: facts.wave, figure: figureOf(facts) }))
    .filter(({ figure }) => figure > 0)
    .toSorted((first, second) => second.figure - first.figure)
    .slice(0, SHOWN_WAVES)
    .map(({ wave, figure }) => ({ wave: wave.id, tag: wave.tag, figure: format(figure) }));
}

// Trend and outliers

function daysOf(waves: readonly SummaryWaveFacts[]): InsightDay[] {
  const byDay = Map.groupBy(waves, ({ wave }) => wave.began.slice(0, "YYYY-MM-DD".length));
  return [...byDay]
    .map(([day, dayWaves]) => ({ day, span: spanOf(dayWaves) }))
    .filter(({ span }) => span.merged > 0)
    .toSorted((first, second) => first.day.localeCompare(second.day))
    .map(({ day, span }) => {
      const tasks = withRounds(tasksOf(span));
      const sentBack = tasks.filter(isSentBack).length;
      return { day, tasks: span.merged, costPerTask: costPerTask(span), taskMs: medianTaskMs(tasksOf(span)), sentBackShare: tasks.length === 0 ? null : sentBack / tasks.length };
    });
}

/** Each with the role that lies furthest above its usual cost per task in these waves; waves of unknown cost are left out. */
function costliestOf(recent: Span): SummaryWave[] {
  const compared = recent.waves.flatMap((facts) => {
    const cost = waveCost(facts);
    return cost === null || facts.merged < MIN_OUTLIER_TASKS ? [] : [{ facts, cost, perTask: cost / facts.merged }];
  });
  const box = fiveNumbers(compared.map(({ perTask }) => perTask));
  if (box === null || compared.length < MIN_WAVES) return [];
  const threshold = box.q3 + OUTLIER_IQR_FACTOR * (box.q3 - box.q1);
  const rolePerTask = (facts: SummaryWaveFacts, role: AgentType): number | null => {
    const cost = waveCost(facts, role);
    return cost === null ? null : cost / facts.merged;
  };
  return compared
    .filter(({ perTask }) => perTask > threshold)
    .toSorted((first, second) => second.cost - first.cost)
    .slice(0, SHOWN_COSTLIEST)
    .map(({ facts, cost, perTask }) => {
      const [furthest] = rolesOf([facts])
        .flatMap((role) => {
          const roleCost = rolePerTask(facts, role);
          return roleCost === null ? [] : [{ role, cost: roleCost, usual: fiveNumbers(known(compared.map((other) => rolePerTask(other.facts, role))))!.median }];
        })
        .toSorted((first, second) => second.cost - second.usual - (first.cost - first.usual));
      const figure = `${dollars(perTask)} per task, usual ${dollars(box.median)}. ${plural(facts.merged, "task")}, ${dollars(cost)}. Furthest above usual: ${furthest.role}, ${dollars(furthest.cost)} against ${dollars(furthest.usual)}`;
      return { wave: facts.wave.id, tag: facts.wave.tag, figure };
    });
}

// Words

const isNotable = (now: number, before: number): boolean => Math.abs(now - before) >= MIN_CHANGE * before && now !== before;
const dollars = (value: number): string => `$${value.toFixed(2)}`;
const percent = (fraction: number): string => `${Math.round(fraction * 100)}%`;

function minutes(ms: number): string {
  const total = ms / MINUTE_MS;
  return total < 10 ? `${total.toFixed(1)} min` : total < 120 ? `${Math.round(total)} min` : `${(total / 60).toFixed(1)} h`;
}

/** `now` against `before`: a percentage up to a doubling, a factor above it ("times as much"). */
function changeText(now: number, before: number, measure = "much"): string {
  if (before > 0 && now / before >= 2) return `${(now / before).toFixed(1)} times as ${measure} as before`;
  return `${percent(Math.abs(now - before) / before)} ${now > before ? "more" : "less"} than before`;
}
