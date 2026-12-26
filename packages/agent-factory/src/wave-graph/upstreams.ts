/**
 * The pure rules of goals and links joined with waves (contract wave-links): which wave of a goal is its current one,
 * which upstreams hold back a step of the dependent, how a person reads an upstream and whether it goes on by itself.
 * - What an upstream is and how far it got is looked up by `wave/wave-links.ts`, which reads stores and git; the rules
 *   here take the few fields of a wave they need, so that any wave type of the areas above fits
 * - Waiting that follows from the upstreams is judged and worded in `waiting.ts`
 */
import type { WaveStage } from "../answers.ts";
import { short } from "../base/util.ts";
import { linksHolding, type LinkStep, type UpstreamLink, type UpstreamState } from "./goal-links.ts";

/** What the rules read of an upstream's wave. */
export type UpstreamWave = { id: string; tag: string; stage: WaveStage };

export type Upstream<Wave extends UpstreamWave = UpstreamWave> = UpstreamLink & {
  /** The upstream's current wave; null when it has none, was deleted or removed, or cannot be read (`open`). */
  wave: Wave | null;
  /** The plan name of the upstream; null: a wave of no plan, or a deleted goal. */
  planName: string | null;
};

type ServingWave = { specifications?: readonly string[] };

/** Wave ids have the shape of task ids (`crypto.randomUUID`): never a path separator, and never the id of a goal. */
const WAVE_ID = /^[0-9a-f-]{36}$/;

export function isWaveId(id: string): boolean {
  return WAVE_ID.test(id);
}

/** Whether the wave's upstreams follow from its goals' links; any other wave names them in `after`. */
export const servesGoals = (wave: ServingWave): boolean => (wave.specifications ?? []).length > 0;

/** The current wave of a goal among `waves`, oldest first: the newest that serves it and is not cancelled, else the newest cancelled one. */
export function currentWave<Wave extends ServingWave & { stage: WaveStage }>(goalId: string, waves: readonly Wave[]): Wave | undefined {
  const serving = waves.filter((wave) => wave.specifications?.includes(goalId));
  return serving.findLast((wave) => wave.stage !== "cancelled") ?? serving.at(-1);
}

/** The upstreams that still hold back `step`; empty: it may go on. */
export function upstreamsHolding<Wave extends UpstreamWave>(step: LinkStep, upstreams: readonly Upstream<Wave>[]): Upstream<Wave>[] {
  const holding = new Set(linksHolding(step, upstreams));
  return upstreams.filter((upstream) => holding.has(upstream.link));
}

/** One entry per upstream, however many goals link to it. */
export function distinctUpstreams<Wave extends UpstreamWave>(upstreams: readonly Upstream<Wave>[]): Upstream<Wave>[] {
  return [...new Map(upstreams.map((upstream) => [upstream.link.id, upstream])).values()];
}

/** Whether the upstream was cancelled or deleted: nothing the factory does lets its dependents go on. */
export const isLost = ({ state }: Pick<Upstream, "state">): boolean => state === "cancelled" || state === "deleted";

/** Whether the upstream goes on only once someone acts. */
export const standsStill = (upstream: Upstream): boolean => isLost(upstream) || upstream.wave?.stage === "blocked";

/** Why an upstream does not go on by itself, or is not known to; null for one that does. */
const STANDSTILL: Partial<Record<UpstreamState, string>> = { no_wave: "has no wave yet", cancelled: "was cancelled", deleted: "was deleted" };

/** How a person reads the upstream: its wave's tag, or the goal without one, its plan, and why it cannot go on by itself. */
export function upstreamText({ link, wave, planName, state }: Upstream): string {
  const isWaveNamed = isWaveId(link.id);
  const nameWithoutWave = isWaveNamed ? `wave ${short(link.id)}` : `goal ${link.id}`;
  const name = wave === null ? nameWithoutWave : `wave ${wave.tag}`;
  const place = planName === null ? "" : ` of plan ${planName}`;
  const isUnreadable = wave === null && state === "open";
  const unreadableText = isWaveNamed ? "cannot be read" : "has a wave that cannot be read";
  const standstill = isUnreadable ? unreadableText : STANDSTILL[state];
  return `${name}${place}${standstill === undefined ? "" : `, which ${standstill}`}`;
}
