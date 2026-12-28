/**
 * The `runtime` section of the `insights` answer (contract insights-sections): each covered wave's wall time split into
 * the runtime parts, plus its gate times by kind and step durations by name; `total` sums the covered waves.
 * - Partition by precedence (`RUNTIME_PARTS` order): a sweep over the clipped intervals' boundaries gives each segment
 *   to the first active part; `unaccounted` is the rest of the wall time, so the parts sum exactly to `wallMs`
 * - `orchestrating` is agent span time before the wave's first coder or documenter launch (all of it when none launched)
 * - Gate and step sums are raw fact durations, not clipped: parallel gates overlap, so they stand beside the partition
 * - Scope all adds plan gates (`wave` null, `plan` of a scope wave) to `total`'s gates and steps only
 * - `clip` and `segmentsOf`, the sweep, serve `insights-standstills.ts` too
 * - Pure: reads only its inputs (`RunFacts` of `base/run-facts.ts`, `InsightWave` of `insights.ts`)
 */
import { RUNTIME_PARTS, type GateKind, type GateTime, type RuntimeBreakdown, type RuntimeInsight, type RuntimePart, type TimeShare } from "../answers.ts";
import type { GateFact, RunFacts, RuntimeSpan, SpanKind } from "../base/run-facts.ts";
import { INFRA_EXIT, KILLED_EXIT } from "../task/state.ts";
import type { InsightWave } from "./insights.ts";

const PART_OF_SPAN: Record<SpanKind, RuntimePart> = { agent: "agents", slot_wait: "slotWait", review_wait: "reviewWait", answer_wait: "answerWait", landing: "landing" };
const WORKER_ROLES: readonly string[] = ["coder", "documenter"];

/** ms since the epoch. */
export type Window = { startMs: number; endMs: number };
/** A stretch of time claimed by `part`. */
export type Interval<Part extends string> = Window & { part: Part };

/** The `RuntimeInsight` of `waves`; a live wave's wall time runs to `at`. */
export function runtimeOf(waves: readonly InsightWave[], facts: RunFacts, at: string, scope: "all" | "wave"): RuntimeInsight {
  const covered = new Set(facts.coveredWaves);
  const spansByWave = Map.groupBy(facts.spans, (span) => span.wave);
  const gatesByWave = Map.groupBy(facts.gates, (gate) => gate.wave);
  const coveredWaves = waves.filter((wave) => covered.has(wave.id));
  const breakdowns = new Map(
    coveredWaves.map((wave) => [wave.id, breakdownOf(wave, spansByWave.get(wave.id) ?? [], gatesByWave.get(wave.id) ?? [], firstWorkerLaunchMs(wave, facts), at)]),
  );
  const totalGates = coveredWaves.flatMap((wave) => gatesByWave.get(wave.id) ?? []);
  if (scope === "all") totalGates.push(...planGates(waves, facts.gates));
  return {
    waves: waves.map((wave) => ({ wave: wave.id, tag: wave.tag, breakdown: breakdowns.get(wave.id) ?? null })),
    total: breakdowns.size === 0 ? null : totalOf([...breakdowns.values()], totalGates),
  };
}

function breakdownOf(wave: InsightWave, spans: readonly RuntimeSpan[], gates: readonly GateFact[], firstWorkerMs: number, at: string): RuntimeBreakdown {
  const wall = { startMs: Date.parse(wave.began), endMs: Date.parse(wave.ended ?? at) };
  const intervals = [...spans.flatMap((span) => spanIntervals(span, firstWorkerMs)), ...gates.flatMap(gateIntervals)];
  const wallMs = wall.endMs - wall.startMs;
  return { wallMs, parts: sharesOf(partition(intervals, wall), wallMs), gates: gateTimes(gates), steps: stepTimes(gates) };
}

/** An agent span splits at the first worker launch: before it orchestrating, after it agents. */
function spanIntervals(span: RuntimeSpan, firstWorkerMs: number): Interval<RuntimePart>[] {
  const startMs = Date.parse(span.startedAt);
  const endMs = Date.parse(span.endedAt);
  if (span.kind !== "agent") return [{ part: PART_OF_SPAN[span.kind], startMs, endMs }];
  return [
    { part: "orchestrating", startMs, endMs: Math.min(endMs, firstWorkerMs) },
    { part: "agents", startMs: Math.max(startMs, firstWorkerMs), endMs },
  ];
}

function gateIntervals(gate: GateFact): Interval<RuntimePart>[] {
  const startedMs = Date.parse(gate.startedAt);
  return [
    { part: "gateQueue", startMs: Date.parse(gate.queuedAt), endMs: startedMs },
    { part: "gateRun", startMs: startedMs, endMs: Date.parse(gate.endedAt) },
  ];
}

/** `interval` cut to `window`; nothing when no time of it is left. */
export function clip<Part extends string>({ part, startMs, endMs }: Interval<Part>, window: Window): Interval<Part>[] {
  const clipped = { part, startMs: Math.max(startMs, window.startMs), endMs: Math.min(endMs, window.endMs) };
  return clipped.endMs > clipped.startMs ? [clipped] : [];
}

/** `window` in the segments between the intervals' boundaries, in order, each given to the first active part in `precedence`; `part` null: none is active. */
export function segmentsOf<Part extends string>(intervals: readonly Interval<Part>[], precedence: readonly Part[], window: Window): (Window & { part: Part | null })[] {
  const boundaries = intervals.flatMap((interval) => clip(interval, window)).flatMap(({ part, startMs, endMs }) => [
    { atMs: startMs, part, change: 1 },
    { atMs: endMs, part, change: -1 },
  ]);
  boundaries.sort((first, second) => first.atMs - second.atMs);
  const active = new Map<Part, number>();
  const segments: (Window & { part: Part | null })[] = [];
  let startMs = window.startMs;
  const closeSegment = (endMs: number) => {
    const part = precedence.find((candidate) => (active.get(candidate) ?? 0) > 0) ?? null;
    if (endMs > startMs) segments.push({ part, startMs, endMs });
    startMs = endMs;
  };
  for (const { atMs, part, change } of boundaries) {
    closeSegment(atMs);
    active.set(part, (active.get(part) ?? 0) + change);
  }
  closeSegment(window.endMs);
  return segments;
}

/** ms per part, by `RUNTIME_PARTS` order where several are active. */
function partition(intervals: readonly Interval<RuntimePart>[], wall: Window): Record<RuntimePart, number> {
  const ms = zeroPerPart();
  for (const { part, startMs, endMs } of segmentsOf(intervals, RUNTIME_PARTS, wall)) ms[part ?? "unaccounted"] += endMs - startMs;
  return ms;
}

function zeroPerPart(): Record<RuntimePart, number> {
  return Object.fromEntries(RUNTIME_PARTS.map((part) => [part, 0])) as Record<RuntimePart, number>;
}

function sharesOf(ms: Record<RuntimePart, number>, wallMs: number): Record<RuntimePart, TimeShare> {
  const share = (partMs: number) => (wallMs === 0 ? null : partMs / wallMs);
  return Object.fromEntries(RUNTIME_PARTS.map((part) => [part, { ms: ms[part], share: share(ms[part]) }])) as Record<RuntimePart, TimeShare>;
}

function gateTimes(gates: readonly GateFact[]): Partial<Record<GateKind, GateTime>> {
  const times: Partial<Record<GateKind, GateTime>> = {};
  for (const gate of gates) {
    const time = (times[gate.kind] ??= { runs: 0, failed: 0, queueMs: 0, runMs: 0 });
    const { queueMs, runMs } = gateDurations(gate);
    time.runs += 1;
    if (isFailedCheck(gate)) time.failed += 1;
    time.queueMs += queueMs;
    time.runMs += runMs;
  }
  return times;
}

export function gateDurations({ queuedAt, startedAt, endedAt }: GateFact): { queueMs: number; runMs: number } {
  const startedMs = Date.parse(startedAt);
  return { queueMs: startedMs - Date.parse(queuedAt), runMs: Date.parse(endedAt) - startedMs };
}

/** Whether a check failed: a killed run or a broken environment says nothing about the change. */
export function isFailedCheck({ passed, steps }: GateFact): boolean {
  const exit = steps.at(-1)?.exit;
  return !passed && exit !== INFRA_EXIT && exit !== KILLED_EXIT;
}

function stepTimes(gates: readonly GateFact[]): RuntimeBreakdown["steps"] {
  const byName = new Map<string, { name: string; runs: number; ms: number }>();
  for (const step of gates.flatMap((gate) => gate.steps)) {
    const sum = byName.get(step.name) ?? { name: step.name, runs: 0, ms: 0 };
    sum.runs += 1;
    sum.ms += step.durationMs;
    byName.set(step.name, sum);
  }
  return [...byName.values()].sort((first, second) => second.ms - first.ms);
}

function totalOf(breakdowns: readonly RuntimeBreakdown[], gates: readonly GateFact[]): RuntimeBreakdown {
  const wallMs = breakdowns.reduce((sum, breakdown) => sum + breakdown.wallMs, 0);
  const partMs = (part: RuntimePart) => breakdowns.reduce((sum, breakdown) => sum + breakdown.parts[part].ms, 0);
  const ms = Object.fromEntries(RUNTIME_PARTS.map((part) => [part, partMs(part)])) as Record<RuntimePart, number>;
  return { wallMs, parts: sharesOf(ms, wallMs), gates: gateTimes(gates), steps: stepTimes(gates) };
}

/** Gates of no wave run for a scope wave's plan. */
function planGates(waves: readonly InsightWave[], gates: readonly GateFact[]): GateFact[] {
  const plans = new Set(waves.map((wave) => wave.plan).filter((plan) => plan !== ""));
  return gates.filter((gate) => gate.wave === null && gate.plan !== null && plans.has(gate.plan));
}

/** ms of the wave's first coder or documenter launch; Infinity when none launched. */
function firstWorkerLaunchMs(wave: InsightWave, facts: RunFacts): number {
  const workerLaunches = facts.launches.filter((launch) => launch.wave === wave.id && WORKER_ROLES.includes(launch.role));
  return Math.min(Infinity, ...workerLaunches.map((launch) => Date.parse(launch.at)));
}

