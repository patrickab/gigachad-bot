/**
 * The `measures` and `comparison` sections of the `insights` answer (contract insights-comparison): per wave its time
 * from start to merge, its waits, what its wake-ups and reviews cost, and these figures before and after a time or a
 * release, per set of coder models.
 * - Pure: reads only its inputs (`RunFacts` of `base/run-facts.ts`, `InsightWave` of `insights.ts`)
 * - A wave without launch facts starts at its run's first call, one without wake-up facts has unknown wake-ups, a review
 *   without a scope counts as `unknown`
 * - Releases are ordered by their first recorded launch in `facts`, so a comparison needs the facts of all waves
 */
import { WAKE_REASONS, type AgentType, type ComparedGroup, type WaveComparison, type WaveMeasures, type WaveTableRow } from "../answers.ts";
import { fiveNumbers, known, sumKnown } from "../agents/metrics.ts";
import type { LaunchFact, OrchestratorTurnFact, RunFacts } from "../base/run-facts.ts";
import { FactoryError } from "../base/util.ts";
import type { InsightWave } from "./insights.ts";

type WakeUps = NonNullable<WaveMeasures["wakeUps"]>;
type Reviews = WaveMeasures["reviews"];
type Side = "before" | "after";
type SplitPoint = WaveComparison["split"];

/** Tells a time from a release: a commit holds no dash. */
const ISO_DATE = /^\d{4}-\d{2}-\d{2}/;

/** One per wave, in the order of `waves`; an open wait runs to the wave's end, else to `at`. */
export function measuresOf(waves: readonly InsightWave[], facts: RunFacts, at: string): WaveMeasures[] {
  const launchesByWave = Map.groupBy(byTime(facts.launches), (launch) => launch.wave);
  const turnsByWave = Map.groupBy(facts.orchestratorTurns, (turn) => turn.wave);
  return waves.map((wave) => waveMeasures(wave, launchesByWave.get(wave.id) ?? [], turnsByWave.get(wave.id) ?? [], at));
}

/**
 * The merged waves of `measures` before and after `asked`, a time or a release's commit or unique prefix; `invalid` when
 * it is neither.
 */
export function comparisonOf(measures: readonly WaveMeasures[], facts: RunFacts, asked: string): WaveComparison {
  const releases = releaseStarts(facts.launches);
  const split = splitPointOf(asked, releases);
  const merged = measures.filter((wave) => wave.mergedAt !== null);
  const releaseOrder = releases.map(({ release }) => release);
  const sideOf = (wave: WaveMeasures) => (split.release === null ? sideOfTime(wave, split.at) : sideOfRelease(wave, split.release, releaseOrder));
  const wavesBySide = Map.groupBy(merged, sideOf);
  return {
    split,
    before: groupsOf(wavesBySide.get("before") ?? []),
    after: groupsOf(wavesBySide.get("after") ?? []),
    leftOut: (wavesBySide.get(null) ?? []).map(({ wave }) => wave),
  };
}

/** `launches`: the wave's own, oldest first. */
function waveMeasures(wave: InsightWave, launches: readonly LaunchFact[], turns: readonly OrchestratorTurnFact[], at: string): WaveMeasures {
  const { id, tag, plan, mergedAt, table } = wave;
  const end = wave.ended ?? at;
  const startedAt = startOf(wave, launches);
  const startToMergeMs = mergedAt === null || startedAt === null ? null : Date.parse(mergedAt) - Date.parse(startedAt);
  const mergeHoldMs = waitMs(wave.mergeHold, end);
  return {
    wave: id,
    tag,
    plan,
    release: launches[0]?.release ?? null,
    releases: [...new Set(launches.flatMap(({ release }) => release ?? []))],
    coderModels: coderModelsOf(table.rows, launches),
    startedAt,
    mergedAt,
    startToMergeMs,
    queuedMs: waitMs(wave.queued, end),
    mergeHoldMs,
    workMs: startToMergeMs === null ? null : startToMergeMs - mergeHoldMs,
    cost: rowsCost(table.rows),
    orchestratorCost: roleCost(table.rows, "orchestrator"),
    reviewCost: roleCost(table.rows, "reviewer"),
    wakeUps: turns.length === 0 ? null : sumWakeUps(turns.map(({ reason, acted, usage }) => ({ reason, count: 1, acted: acted === true ? 1 : 0, cost: usage?.cost ?? null }))),
    reviews: sumReviews(wave.reviews.map(({ scope, usage, wallMs }) => ({ scope: scope ?? "unknown", count: 1, cost: usage.cost, ms: wallMs }))),
  };
}

/** The first launch of its orchestrator, else of any agent; by its runs for a wave that predates the launch facts. */
function startOf(wave: InsightWave, launches: readonly LaunchFact[]): string | null {
  const launch = launches.find(({ role }) => role === "orchestrator") ?? launches[0];
  if (launch !== undefined) return launch.at;
  const runs = wave.runs.toSorted((first, second) => first.started.localeCompare(second.started));
  const run = runs.find(({ type }) => type === "orchestrator") ?? runs[0];
  return run?.started ?? null;
}

function waitMs({ ms, since }: InsightWave["mergeHold"], end: string): number {
  return since === null ? ms : ms + Date.parse(end) - Date.parse(since);
}

/** As `provider/model`: a table row holds an agent's latest model, the launches also those before it. */
function coderModelsOf(rows: readonly WaveTableRow[], launches: readonly LaunchFact[]): string[] {
  const rowModels = rows.filter(({ role }) => isCoder(role)).flatMap(({ model }) => model ?? []);
  const launchModels = launches.filter(({ role }) => isCoder(role)).flatMap(({ provider, model }) => (model === null ? [] : [provider === null ? model : `${provider}/${model}`]));
  return [...new Set([...rowModels, ...launchModels])].sort();
}

const isCoder = (role: AgentType): boolean => role === "coder" || role === "documenter";

const roleCost = (rows: readonly WaveTableRow[], role: AgentType): number | null => rowsCost(rows.filter((row) => row.role === role));

/** 0 without a row: an agent that never ran is known to have cost nothing. */
function rowsCost(rows: readonly WaveTableRow[]): number | null {
  return rows.length === 0 ? 0 : sumKnown(rows.map(({ cost }) => cost));
}

/** One entry per reason, in the order of `WAKE_REASONS`. */
function sumWakeUps(wakeUps: WakeUps): WakeUps {
  const sums = [...Map.groupBy(wakeUps, ({ reason }) => reason)].map(([reason, ofReason]) => ({
    reason,
    count: sum(ofReason.map(({ count }) => count)),
    acted: sum(ofReason.map(({ acted }) => acted)),
    cost: sumKnown(ofReason.map(({ cost }) => cost)),
  }));
  return sums.sort((first, second) => WAKE_REASONS.indexOf(first.reason) - WAKE_REASONS.indexOf(second.reason));
}

/** One entry per scope, by its name. */
function sumReviews(reviews: Reviews): Reviews {
  const sums = [...Map.groupBy(reviews, ({ scope }) => scope)].map(([scope, ofScope]) => ({
    scope,
    count: sum(ofScope.map(({ count }) => count)),
    cost: sumKnown(ofScope.map(({ cost }) => cost)),
    ms: sum(ofScope.map(({ ms }) => ms)),
  }));
  return sums.sort((first, second) => first.scope.localeCompare(second.scope));
}

const sum = (values: readonly number[]): number => values.reduce((total, value) => total + value, 0);

const byTime = (launches: readonly LaunchFact[]): LaunchFact[] => launches.toSorted((first, second) => first.at.localeCompare(second.at));

/** Every release that launched an agent with the time of its first launch, in that order. */
function releaseStarts(launches: readonly LaunchFact[]): { release: string; at: string }[] {
  const starts = new Map<string, string>();
  for (const { release, at } of byTime(launches)) {
    if (release !== null && !starts.has(release)) starts.set(release, at);
  }
  return [...starts].map(([release, at]) => ({ release, at }));
}

function splitPointOf(asked: string, releases: readonly { release: string; at: string }[]): SplitPoint {
  const time = new Date(asked);
  const isTime = ISO_DATE.test(asked) && !Number.isNaN(time.getTime());
  if (isTime) return { at: time.toISOString(), release: null };
  const matches = releases.filter(({ release }) => release.startsWith(asked));
  if (matches.length === 0) throw new FactoryError("invalid", `insights: split must be an ISO time or a release that launched an agent, got "${asked}"`);
  if (matches.length > 1) throw new FactoryError("invalid", `insights: split "${asked}" matches ${matches.length} releases: ${matches.map(({ release }) => release).join(", ")}`);
  return matches[0]!;
}

/** null: the merged wave ran on both sides of `at`, or its start is unknown. */
function sideOfTime({ startedAt, mergedAt }: WaveMeasures, at: string): Side | null {
  if (mergedAt !== null && mergedAt < at) return "before";
  return startedAt !== null && startedAt >= at ? "after" : null;
}

/** null: the wave ran on releases of both sides, or on no known one. */
function sideOfRelease({ releases }: WaveMeasures, asked: string, releaseOrder: readonly string[]): Side | null {
  if (releases.length === 0) return null;
  const askedIndex = releaseOrder.indexOf(asked);
  const earlierCount = releases.filter((release) => releaseOrder.indexOf(release) < askedIndex).length;
  if (earlierCount === releases.length) return "before";
  return earlierCount === 0 ? "after" : null;
}

/** The group of all `waves`, then one per set of coder models, by their names. */
function groupsOf(waves: readonly WaveMeasures[]): ComparedGroup[] {
  const wavesByModels = Map.groupBy(waves, ({ coderModels }) => coderModels.join(", "));
  const modelGroups = [...wavesByModels].sort(([first], [second]) => first.localeCompare(second)).map(([, ofModels]) => groupOf(ofModels, ofModels[0]!.coderModels));
  return [groupOf(waves, null), ...modelGroups];
}

function groupOf(waves: readonly WaveMeasures[], coderModels: string[] | null): ComparedGroup {
  const box = (figureOf: (wave: WaveMeasures) => number | null) => fiveNumbers(known(waves.map(figureOf)));
  const recordedWakeUps = waves.flatMap(({ wakeUps }) => (wakeUps === null ? [] : [wakeUps]));
  return {
    coderModels,
    waves: waves.length,
    startToMergeMs: box((wave) => wave.startToMergeMs),
    workMs: box((wave) => wave.workMs),
    queuedMs: box((wave) => wave.queuedMs),
    mergeHoldMs: box((wave) => wave.mergeHoldMs),
    cost: box((wave) => wave.cost),
    orchestratorCost: box((wave) => wave.orchestratorCost),
    reviewCost: box((wave) => wave.reviewCost),
    wakeUps: recordedWakeUps.length === 0 ? null : { waves: recordedWakeUps.length, byReason: sumWakeUps(recordedWakeUps.flat()) },
    reviews: sumReviews(waves.flatMap(({ reviews }) => reviews)),
  };
}
