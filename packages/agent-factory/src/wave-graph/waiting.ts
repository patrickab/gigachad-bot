/**
 * The pure rules of what waits and what is stuck (contracts work-graph and wave-links): how both follow along what a node
 * of the work graph, a wave or a started plan waits for, and the sentences that say why.
 * - Behind something that does not go on by itself a dependent reads stuck, else waiting
 * - The caller says which upstreams hold a node back, and judges a node by itself first: only one without such a
 *   judgement is judged by what it waits for
 */
import type { WorkNode } from "../answers.ts";
import { short } from "../base/util.ts";
import { distinctUpstreams, isLost, servesGoals, standsStill, upstreamText, type Upstream, type UpstreamWave } from "./upstreams.ts";

export type Judgement = Pick<WorkNode, "state" | "why" | "waitingFor">;
/** Something that holds a node back, as `why` names it; `isStandstill`: it does not go on by itself. */
export type Obstacle = { text: string; isStandstill: boolean };
/** An obstacle that is a node itself, whose own judgement tells whether it goes on. */
export type AwaitedNode = { key: string; name: string };
/** A wave or task. `own`: its judgement by itself; null while what it waits for decides. */
export type Dependent = { key: string; own: Judgement | null; awaited: (AwaitedNode | Obstacle)[] };

/** The judgement of a node held back by `obstacles`, all of them named. */
function judgeWaiting(obstacles: readonly Obstacle[]): Judgement {
  if (obstacles.length === 0) return { state: "waiting", why: null };
  const isStuck = obstacles.some(({ isStandstill }) => isStandstill);
  // Two goals of one wave may need the same upstream.
  const names = [...new Set(obstacles.map(({ text }) => text))];
  return { state: isStuck ? "stuck" : "waiting", why: `it waits for ${names.join("; ")}` };
}

/** The judgement of each dependent by key, those without one of their own along what they wait for. */
export function judgeDependents(dependents: readonly Dependent[]): Map<string, Judgement> {
  const byKey = new Map(dependents.map((dependent) => [dependent.key, dependent]));
  const judgements = new Map<string, Judgement>();
  const obstacleOf = ({ key, name }: AwaitedNode): Obstacle => {
    const { state } = judge(byKey.get(key)!);
    const isStandstill = state === "cancelled" || state === "stuck";
    return { text: isStandstill ? `${name}, which is ${state}` : name, isStandstill };
  };
  const judge = (dependent: Dependent): Judgement => {
    const known = judgements.get(dependent.key);
    if (known !== undefined) return known;
    // Ends the walk on a cycle, which only a hand-edited log holds.
    judgements.set(dependent.key, { state: "waiting", why: null });
    const obstacles = dependent.awaited.map((awaited) => ("key" in awaited ? obstacleOf(awaited) : awaited));
    const judgement = dependent.own ?? judgeWaiting(obstacles);
    judgements.set(dependent.key, judgement);
    return judgement;
  };
  dependents.forEach(judge);
  return judgements;
}

/** What the upstream holds back with; `nodeIds`: the waves that are nodes. */
export function awaitedUpstream(upstream: Upstream, nodeIds: ReadonlySet<string>): AwaitedNode | Obstacle {
  const { wave } = upstream;
  const text = upstreamText(upstream);
  if (isLost(upstream)) return { text, isStandstill: true };
  if (wave === null) return { text, isStandstill: false };
  if (nodeIds.has(wave.id)) return { key: wave.id, name: text };
  return wave.stage === "blocked" ? { text: `${text}, which is stuck`, isStandstill: true } : { text, isStandstill: false };
}

/**
 * Of the upstreams that hold back the steps of the plan `planName`, those it waits for in the end: a wave or goal of the
 * plan itself that goes on by itself is held back too, by what is named beside it. All when there is no other.
 */
export function rootUpstreams<Wave extends UpstreamWave>(planName: string, holding: readonly Upstream<Wave>[]): Upstream<Wave>[] {
  const upstreams = distinctUpstreams(holding);
  const isHeldItself = (upstream: Upstream) => upstream.planName === planName && !standsStill(upstream);
  const roots = upstreams.filter((upstream) => !isHeldItself(upstream));
  return roots.length > 0 ? roots : upstreams;
}

/** The judgement of a started plan that the upstreams `holding`, at least one, alone hold back; those standing still are named alone. */
export function judgeHeldPlan(holding: readonly Upstream[]): Pick<Judgement, "state" | "why"> {
  const standing = holding.filter(standsStill);
  const isStuck = standing.length > 0;
  const named = isStuck ? standing : holding;
  return { state: isStuck ? "stuck" : "waiting", why: `it waits for ${named.map(upstreamText).join("; ")}` };
}

/** Why a wave waits whose next step, its start or its merge, the upstreams `holding` hold back, as a sentence; null without any. */
export function waveWaitText(step: "start" | "merge", holding: readonly Upstream[]): string | null {
  if (holding.length === 0) return null;
  const names = holding.map(upstreamText).join("; ");
  return step === "start" ? `it starts once it can build on ${names}` : `its tasks are done; it reviews once merged: ${names}`;
}

/** What the supervisor of `wave` is told of a lost upstream. It names the upstream wave by its id too: a second wave of the goal that is cancelled is told again. */
export function lostUpstreamText(wave: { tag: string; specifications?: readonly string[] }, upstream: Upstream): string {
  const id = upstream.wave === null ? "" : ` (${short(upstream.wave.id)})`;
  const replacement = upstream.state === "cancelled" ? "A new wave for that goal lets it go on, or " : "";
  const wayOut = servesGoals(wave) ? `${replacement}graph.apply removes the link` : "waves.update changes its after while none of its tasks started, waves.cancel ends it";
  return `Wave ${wave.tag} keeps its work and waits for ${upstreamText(upstream)}${id}. ${wayOut}.`;
}
