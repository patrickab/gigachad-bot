/**
 * The `standstills` section of the `insights` answer (contract standstill): how often and how long waves stood still,
 * per plan, week and cause. Computed from the wave's log and the run facts alone, never from a recorded duration, so
 * waves of every release are measured alike.
 * - A standstill is a stretch of at least `SHORTEST_STANDSTILL_MS` without a recorded span or gate and without a rest on
 *   purpose: queued, held for an upstream's merge, reviewing, merging, an open question of its orchestrator or a coder,
 *   or the wait for the gate proof of its base, which the next stage event ends, or the first span or gate after it that
 *   is not the orchestrator's: the proof holds back the tasks, not its turns
 * - The runner writes the stage event that names the cause just after the last work ended, so a stretch takes the cause
 *   in force for most of it, not the one at its first moment
 * - A coder's question passed on to the supervisor has no answer in the log: the coder's next span closes it
 * - A span or gate is recorded when it ends: the last stretch of a live wave counts only when the wave is known to rest
 * - Pure: `insights.ts` reads the logs, `insights-runtime.ts` gives the sweep
 */
import type { StandstillFigure, StandstillInsight } from "../answers.ts";
import type { GateFact, RunFacts, RuntimeSpan } from "../base/run-facts.ts";
import { isOrchestratorQuestionOpenAt } from "../wave/wave-questions.ts";
import { applyWaveEvent, initialFold, isGateProofWaitDetail, type WaveEvent, type WaveFile, type WaveFold } from "../wave/wave-record.ts";
import type { InsightWave } from "./insights.ts";
import { clip, segmentsOf, type Interval, type Window } from "./insights-runtime.ts";

const SHORTEST_STANDSTILL_MS = 5 * 60 * 1000;
const DAYS_PER_WEEK = 7;

type Cause = StandstillFigure["cause"];
type StageEvent = Extract<WaveEvent, { kind: "stage" }>;

/** What a wave's log says of the times nothing of it runs; times ISO. */
export type WaveRests = {
  /**
   * From `at` until the next one: the cause of a standstill then, null while the wave rests on purpose. `isProofWait`:
   * until a task is at work it rests on purpose too, for the gate proof of its base.
   */
  phases: { at: string; cause: Cause | null; isProofWait?: true }[];
  /** `task`: the id of the task whose coder asked, null for the orchestrator's own; `answeredAt` null: the log names no answer. */
  questions: { askedAt: string; answeredAt: string | null; task: string | null }[];
  /** It ended, or stands still, is blocked or interrupted now: no work of it goes on that the run facts do not show yet. */
  isAtRest: boolean;
};

/** A stretch in which the wave stood still. */
export type Standing = Window & { cause: Cause };

export function restsOf({ declaration, events }: Pick<WaveFile, "declaration" | "events">, isAtRest: boolean): WaveRests {
  return { phases: phasesOf({ declaration, events }), questions: events.flatMap((_, index) => questionAt(events, index)), isAtRest };
}

function phasesOf({ declaration, events }: Pick<WaveFile, "declaration" | "events">): WaveRests["phases"] {
  const fold = initialFold(declaration);
  let stageEvent: StageEvent | null = null;
  const phases: WaveRests["phases"] = [{ at: declaration.createdAt, cause: causeOf(fold, stageEvent) }];
  for (const event of events) {
    applyWaveEvent(fold, declaration, event);
    if (event.kind === "stage") stageEvent = event;
    const cause = causeOf(fold, stageEvent);
    const isProofWait = isGateProofWaitDetail(stageEvent?.detail ?? "");
    const last = phases.at(-1)!;
    if (cause === last.cause && isProofWait === (last.isProofWait ?? false)) continue;
    phases.push({ at: event.at, cause, ...(isProofWait && { isProofWait }) });
  }
  return phases;
}

/** `stageEvent`: the last one of the log. */
function causeOf({ stage, reason, mergeHold }: WaveFold, stageEvent: StageEvent | null): Cause | null {
  if (mergeHold.since !== null) return null;
  if (stage === "blocked") return reason ?? "unrecorded";
  if (stage === "building") return stageEvent?.standstill ?? "unrecorded";
  return stage === "orchestrating" ? "unrecorded" : null;
}

/** The question the event at `index` asks or passes on; nothing for another event. */
function questionAt(events: readonly WaveEvent[], index: number): WaveRests["questions"] {
  const event = events[index]!;
  if (event.kind !== "note" || event.by !== "orchestrator") return [];
  const { at: askedAt, taskId: task } = event;
  if (task !== null) return [{ askedAt, answeredAt: null, task }];
  const isAnswered = (count: number) => !isOrchestratorQuestionOpenAt(events.slice(0, count), index);
  // An answer may stand before its question.
  if (isAnswered(index + 1)) return [];
  const answer = events.find((later, position) => position > index && (later.kind === "message" || later.kind === "answered") && isAnswered(position + 1));
  return [{ askedAt, answeredAt: answer?.at ?? null, task }];
}

/** The `StandstillInsight` of `waves`, the longest figure first; a live wave is measured to `at`. */
export function standstillsOf(waves: readonly InsightWave[], facts: RunFacts, at: string): StandstillInsight {
  const covered = new Set(facts.coveredWaves);
  const coveredWaves = waves.filter((wave) => covered.has(wave.id));
  const figures = new Map<string, StandstillFigure>();
  for (const { wave, standings } of standingsByWave(coveredWaves, facts, at)) {
    for (const { startMs, endMs, cause } of standings) {
      const week = weekOf(startMs);
      const key = JSON.stringify([wave.plan, week, cause]);
      const figure = figures.get(key) ?? { plan: wave.plan, week, cause, count: 0, ms: 0 };
      figures.set(key, { ...figure, count: figure.count + 1, ms: figure.ms + endMs - startMs });
    }
  }
  return {
    coveredWaves: coveredWaves.length,
    uncoveredWaves: waves.length - coveredWaves.length,
    figures: [...figures.values()].sort((first, second) => second.ms - first.ms),
  };
}

/** The standstills of each of `waves`, which the facts cover, in order. */
export function standingsByWave(waves: readonly InsightWave[], facts: RunFacts, at: string): { wave: InsightWave; standings: Standing[] }[] {
  const spansByWave = Map.groupBy(facts.spans, (span) => span.wave);
  const gatesByWave = Map.groupBy(facts.gates, (gate) => gate.wave);
  return waves.map((wave) => {
    const spans = spansByWave.get(wave.id) ?? [];
    return { wave, standings: standingsOf(wave, spans, gatesByWave.get(wave.id) ?? [], at) };
  });
}

function standingsOf(wave: InsightWave, spans: readonly RuntimeSpan[], gates: readonly GateFact[], at: string): Standing[] {
  const { phases, questions, isAtRest } = wave.rests;
  const gateWork = gates.map(({ queuedAt, endedAt }) => busy(queuedAt, endedAt));
  const work = [...spans.map(({ startedAt, endedAt }) => busy(startedAt, endedAt)), ...gateWork];
  const taskSpans = spans.filter(({ agent }) => agent?.startsWith("orchestrator:") !== true);
  const taskWork = [...taskSpans.map(({ startedAt, endedAt }) => busy(startedAt, endedAt)), ...gateWork];
  const wall = { startMs: Date.parse(wave.began), endMs: Date.parse(wave.ended ?? at) };
  const causes = phases.map(({ at: from, cause, isProofWait }, index) => ({ part: cause, isProofWait, startMs: Date.parse(from), endMs: Date.parse(phases[index + 1]?.at ?? at) }));
  const proofWaits = causes.flatMap(({ isProofWait, startMs, endMs }) => (isProofWait ? [untilFirstWork({ part: "busy", startMs, endMs }, taskWork)] : []));
  const onPurpose = causes.flatMap(({ part, startMs, endMs }) => (part === null ? [{ part: "busy" as const, startMs, endMs }] : []));
  const asked = questions.map(({ askedAt, answeredAt, task }) => busy(askedAt, answeredAt ?? nextSpanOf(task, spans, askedAt) ?? at));

  const idle = segmentsOf([...work, ...onPurpose, ...proofWaits, ...asked], ["busy"], wall).filter(({ part }) => part === null);
  return idle.flatMap(({ startMs, endMs }) => {
    const isStillOpen = wave.ended === null && endMs === wall.endMs;
    const isTooShort = endMs - startMs < SHORTEST_STANDSTILL_MS;
    const cause = longestCause(causes, { startMs, endMs });
    if (cause === null || isTooShort || (isStillOpen && !isAtRest)) return [];
    return [{ startMs, endMs, cause }];
  });
}

/** `wait` cut at the start of the first work that begins in it. */
function untilFirstWork(wait: Interval<"busy">, work: readonly Interval<"busy">[]): Interval<"busy"> {
  const laterStarts = work.map(({ startMs }) => startMs).filter((startMs) => startMs >= wait.startMs);
  return { ...wait, endMs: Math.min(wait.endMs, ...laterStarts) };
}

function busy(from: string, to: string): Interval<"busy"> {
  return { part: "busy", startMs: Date.parse(from), endMs: Date.parse(to) };
}

/** When the coder of `task` went to work again after `askedAt`. */
function nextSpanOf(task: string | null, spans: readonly RuntimeSpan[], askedAt: string): string | undefined {
  if (task === null) return undefined;
  const starts = spans.filter(({ agent, startedAt }) => agent?.endsWith(`:${task}`) === true && startedAt > askedAt).map(({ startedAt }) => startedAt);
  return starts.sort()[0];
}

/** The cause in force for the most of `stretch`; null: the log gives none. */
function longestCause(causes: readonly (Window & { part: Cause | null })[], stretch: Window): Cause | null {
  const msByCause = new Map<Cause, number>();
  for (const { part, startMs, endMs } of causes) {
    if (part === null) continue;
    for (const inForce of clip({ part, startMs, endMs }, stretch)) msByCause.set(part, (msByCause.get(part) ?? 0) + inForce.endMs - inForce.startMs);
  }
  const [longest] = [...msByCause].sort(([, first], [, second]) => second - first);
  return longest?.[0] ?? null;
}

/** The Monday of the UTC week of `ms`, YYYY-MM-DD. */
function weekOf(ms: number): string {
  const day = new Date(ms);
  const daysSinceMonday = (day.getUTCDay() + DAYS_PER_WEEK - 1) % DAYS_PER_WEEK;
  day.setUTCDate(day.getUTCDate() - daysSinceMonday);
  return day.toISOString().slice(0, "YYYY-MM-DD".length);
}
