/**
 * The pure rules of what waits and what is stuck (contracts work-graph and wave-links): how both follow along what a node
 * of the work graph, a wave or a started plan waits for, with the cause as code and the sentences that say why.
 * - Behind something that does not go on by itself a dependent reads stuck, else waiting
 * - The caller says which upstreams hold a node back, and judges a node by itself first: only one without such a
 *   judgement is judged by what it waits for
 */
import type { WorkCause, WorkNode } from "../answers.ts";
import { short } from "../base/util.ts";
import { distinctUpstreams, isLost, servesGoals, standsStill, upstreamText, type Upstream, type UpstreamWave } from "./upstreams.ts";

export type PlanJudgement = Pick<WorkNode, "state" | "why"> & Required<Pick<WorkNode, "cause" | "waitsFor">>;
export type Judgement = PlanJudgement & Pick<WorkNode, "waitingFor">;
/** The causes by which a node waits for others, the one that needs somebody most first. */
const DEPENDENCY_CAUSES = ["dependency_lost", "dependency_stuck", "dependency"] as const satisfies readonly WorkCause[];
type DependencyCause = (typeof DEPENDENCY_CAUSES)[number];
/** Something that holds a node back, as `why` names it; `nodeId` null: it is no node of the graph. */
export type Obstacle = { text: string; cause: DependencyCause; nodeId: string | null };
/** An obstacle that is a node itself, whose own judgement tells whether it goes on. */
export type AwaitedNode = { id: string; name: string };
/** A wave or task. `own`: its judgement by itself; null while what it waits for decides. */
export type Dependent = { id: string; own: Judgement | null; awaited: (AwaitedNode | Obstacle)[] };

/** The judgement of a node that nothing holds back. */
export const unheld = (state: Exclude<WorkNode["state"], "waiting" | "stuck">): PlanJudgement => ({ state, why: null, cause: null, waitsFor: [] });

export const stuckBy = (cause: WorkCause, why: string | null, waitsFor: string[] = []): PlanJudgement => ({ state: "stuck", why, cause, waitsFor });

/** The judgement of a node held back by others, at least one: `causes` and `nodeIds` of all of them, `names` as `why` says them. */
function judgeHeld(causes: readonly DependencyCause[], names: readonly string[], nodeIds: readonly (string | null)[]): PlanJudgement {
  const cause = DEPENDENCY_CAUSES.find((candidate) => causes.includes(candidate))!;
  // Two goals of one wave may need the same upstream.
  const waitsFor = [...new Set(nodeIds.filter((id) => id !== null))];
  return { state: cause === "dependency" ? "waiting" : "stuck", why: `it waits for ${names.join("; ")}`, cause, waitsFor };
}

/** The judgement of a node held back by `obstacles`, all of them named. */
function judgeWaiting(obstacles: readonly Obstacle[]): Judgement {
  if (obstacles.length === 0) return { state: "waiting", why: null, cause: "start_pending", waitsFor: [] };
  const names = [...new Set(obstacles.map(({ text }) => text))];
  return judgeHeld(obstacles.map(({ cause }) => cause), names, obstacles.map(({ nodeId }) => nodeId));
}

/** The judgement of each dependent by id, those without one of their own along what they wait for. */
export function judgeDependents(dependents: readonly Dependent[]): Map<string, Judgement> {
  const byId = new Map(dependents.map((dependent) => [dependent.id, dependent]));
  const judgements = new Map<string, Judgement>();
  const obstacleOf = ({ id, name }: AwaitedNode): Obstacle => {
    const { state } = judge(byId.get(id)!);
    if (state === "cancelled") return { text: `${name}, which is cancelled`, cause: "dependency_lost", nodeId: id };
    if (state === "stuck") return { text: `${name}, which is stuck`, cause: "dependency_stuck", nodeId: id };
    return { text: name, cause: "dependency", nodeId: id };
  };
  const judge = (dependent: Dependent): Judgement => {
    const known = judgements.get(dependent.id);
    if (known !== undefined) return known;
    // Ends the walk on a cycle, which only a hand-edited log holds.
    judgements.set(dependent.id, judgeWaiting([]));
    const obstacles = dependent.awaited.map((awaited) => ("name" in awaited ? obstacleOf(awaited) : awaited));
    const judgement = dependent.own ?? judgeWaiting(obstacles);
    judgements.set(dependent.id, judgement);
    return judgement;
  };
  dependents.forEach(judge);
  return judgements;
}

function dependencyCause(upstream: Upstream): DependencyCause {
  if (isLost(upstream)) return "dependency_lost";
  return standsStill(upstream) ? "dependency_stuck" : "dependency";
}

/** What the upstream holds back with; `nodeIds`: the waves that are nodes. */
export function awaitedUpstream(upstream: Upstream, nodeIds: ReadonlySet<string>): AwaitedNode | Obstacle {
  const { wave } = upstream;
  const text = upstreamText(upstream);
  const cause = dependencyCause(upstream);
  const nodeId = wave !== null && nodeIds.has(wave.id) ? wave.id : null;
  if (cause === "dependency_lost") return { text, cause, nodeId };
  if (nodeId !== null) return { id: nodeId, name: text };
  return { text: cause === "dependency_stuck" ? `${text}, which is stuck` : text, cause, nodeId };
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

/**
 * The judgement of a started plan that the upstreams `holding`, at least one, alone hold back. `why` names those standing
 * still alone, `waitsFor` the waves of all, also ones that are no node of the graph.
 */
export function judgeHeldPlan(holding: readonly Upstream[]): PlanJudgement {
  const standing = holding.filter(standsStill);
  const named = standing.length > 0 ? standing : holding;
  return judgeHeld(holding.map(dependencyCause), named.map(upstreamText), holding.map(({ wave }) => wave?.id ?? null));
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
