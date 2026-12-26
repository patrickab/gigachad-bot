/**
 * What decides whether an approved plan's start is refused: the approved plan as its start sees it
 * (`approvedSpecifications`) and every refusal of it (`requireStartable`), all checked before anything is created.
 * Read by the start itself (`plan-approval.ts`) and by a plan's standing (`plan-standing.ts`), so both judge alike.
 * - A repository is checked only while the plan's `factory_plans` does not name its store: what lies in a named one
 *   is the plan's own, also the central branch a cut-off start left, which `createPlanStore` replaces
 * - What a goal waits for are its links (`goalLinksOf`), never its `from`. They refuse no start but by a cycle inside the
 *   plan, which only the `from` of old records can hold: a write of links refuses one. `goalUpstreams` joins them with waves
 * - A wave takes the commits of other repositories when it is declared (`waveDependencies`, contract
 *   dependency-checkouts): the approval and a `waves.start` by hand (`dependenciesByHand`) declare none while an upstream
 *   there has not merged
 * - Which branch a plan's store starts from and lands on is `storeTarget`'s, for the check here and for the start
 */
import { basename } from "node:path";
import type { Item } from "memory-store";
import type { GraphNode, PlanSpecification, PlanState, WaveDependency } from "../answers.ts";
import { checkedOutBranch, isAncestor } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { ls } from "../base/store.ts";
import { FactoryError } from "../base/util.ts";
import { isConventionalTitle } from "../task/commitmsg.ts";
import { localBranchExists, requireTarget } from "../task/launch.ts";
import { goalLinksOf, type GoalLink } from "../wave-graph/goal-links.ts";
import { planUpstreams, upstreamsHolding, upstreamText, type WaveUpstream } from "../wave/wave-links.ts";
import type { WaveFold } from "../wave/wave-record.ts";
import { storeDependencies } from "../wave/wave-store.ts";
import { lookBrainstorm, requireBrainstorm, type Brainstorm } from "./brainstorm.ts";
import { recordGraph } from "./brainstorm-graph.ts";
import { readPlanState } from "./plan-state.ts";
import { planSpecificationOf } from "./plan-store.ts";

const RESERVED_PLAN_NAMES = ["map", "brainstorm"];

/** One specification as approval sees it: its links, those of them inside its plan (`buildsOn`) and the supervisor's estimate. */
export type ApprovedSpecification = PlanSpecification & { links: GoalLink[]; buildsOn: string[]; estimate: string | null };
/** `goalTitles`, `goalLinks`: of every live specification, also of other plans, by id. */
export type ApprovedPlan = { brainstormRepo: string; plan: Item; specifications: ApprovedSpecification[]; goalTitles: ReadonlyMap<string, string>; goalLinks: ReadonlyMap<string, GoalLink[]>; openQuestions: GraphNode[]; missingLinks: string[] };

/**
 * The approved plan record `planName` and its specifications, highest priority first; null when it is not approved.
 * `openQuestions`: open questions under the specifications' ideas; `missingLinks`: their links to no live record.
 */
export async function approvedSpecifications(brainstorm: Brainstorm, planName: string): Promise<ApprovedPlan | null> {
  const { logs } = await lookBrainstorm(brainstorm);
  const plan = logs.plan.items.find((item) => item.plan_name === planName && item.approved === "yes");
  if (plan === undefined) return null;
  const items = logs.specification.items.filter((item) => item.plan_name === planName);
  const graph = recordGraph(logs);
  const specificationIds = new Set(items.map((item) => item.id));
  const ideaIds = new Set(items.flatMap((item) => (item.from as string[]).filter((id) => id.startsWith("idea-"))));
  const isOpenQuestionOnIdeas = (node: GraphNode) => node.kind === "question" && node.status === "open" && node.from.some((id) => ideaIds.has(id));
  const openQuestions = graph.nodes.filter(isOpenQuestionOnIdeas);
  const missingLinks = graph.nodes.filter((node) => specificationIds.has(node.id)).flatMap((node) => node.missing);
  const goalLinks = linksByGoal(logs.specification.items);
  const specifications = await Promise.all(
    items.map(async (item) => {
      const specification = await planSpecificationOf(brainstorm, item);
      // A specification written before the estimate field has none.
      const estimate = (item.estimate as string | undefined) || null;
      const links = goalLinks.get(item.id)!;
      const buildsOn = links.map((link) => link.id).filter((id) => specificationIds.has(id));
      return { ...specification, links, buildsOn, estimate };
    }),
  );
  const goalTitles = new Map(logs.specification.items.map((item) => [item.id, String(item.title)]));
  return { brainstormRepo: brainstorm.repo, plan, specifications, goalTitles, goalLinks, openQuestions, missingLinks };
}

/** The first cycle among the specifications' builds-on links, as ids; null when there is none. */
function buildsOnCycle(specifications: ApprovedSpecification[]): string[] | null {
  const byId = new Map(specifications.map((specification) => [specification.id, specification]));
  const done = new Set<string>();
  const visit = (id: string, path: string[]): string[] | null => {
    if (path.includes(id)) return [...path.slice(path.indexOf(id)), id];
    if (done.has(id)) return null;
    for (const next of byId.get(id)?.buildsOn ?? []) {
      const cycle = visit(next, [...path, id]);
      if (cycle !== null) return cycle;
    }
    done.add(id);
    return null;
  };
  for (const id of byId.keys()) {
    const cycle = visit(id, []);
    if (cycle !== null) return cycle;
  }
  return null;
}

/** The links of every one of `specifications`, by its id. */
export const linksByGoal = (specifications: readonly Item[]): Map<string, GoalLink[]> =>
  new Map(specifications.map((item) => [item.id, goalLinksOf(item, specifications)]));

/**
 * What a goal waits for: the upstreams its links name (`linked`), and what its wave takes from other repositories when it
 * is declared. Without a wave, an upstream in the goal's repository is looked through: `elsewhere` holds the upstreams in
 * other repositories so reached, `inherited` the dependencies of the waves so reached whose code the target lacks.
 */
export type GoalUpstreams = { linked: WaveUpstream[]; elsewhere: WaveUpstream[]; inherited: WaveDependency[] };

/** What each of the goals `goalIds` of the plan store `store`, all built in its repository, waits for. `goalLinks`: of every live specification. */
export async function goalUpstreams(store: PlanState, goalIds: readonly string[], goalLinks: ReadonlyMap<string, GoalLink[]>): Promise<Map<string, GoalUpstreams>> {
  const upstreamsOfPlans = new Map<string, Promise<Map<string, WaveUpstream>>>();
  /** The upstreams of a goal of the plan `planName` built in the store's repository. */
  const linkedUpstreams = async (goalId: string, planName: string): Promise<WaveUpstream[]> => {
    const links = goalLinks.get(goalId) ?? [];
    if (links.length === 0) return [];
    const reading = upstreamsOfPlans.get(planName) ?? planUpstreams({ ...store, planName }).then((found) => new Map(found.map((upstream) => [upstream.link.id, upstream])));
    upstreamsOfPlans.set(planName, reading);
    const upstreams = await reading;
    return links.flatMap((link) => upstreams.get(link.id) ?? []);
  };

  const upstreamsOf = async (goalId: string): Promise<GoalUpstreams> => {
    const linked = await linkedUpstreams(goalId, store.planName);
    const reached = new Map(linked.map((upstream) => [upstream.link.id, upstream]));
    // A Map's iteration also visits what is added during it.
    for (const { link, wave, planName, isSameRepository } of reached.values()) {
      const isLookedThrough = isSameRepository && wave === null && planName !== null;
      if (!isLookedThrough) continue;
      for (const further of await linkedUpstreams(link.id, planName)) if (!reached.has(further.link.id)) reached.set(further.link.id, further);
    }
    const all = [...reached.values()];
    // What landed needs no checkout of its own, and its commits may have been squashed since.
    const unlanded = all.filter((upstream) => upstream.isSameRepository && upstream.state !== "held");
    const inherited = unlanded.flatMap((upstream) => upstream.wave?.dependencies ?? []);
    return { linked, elsewhere: all.filter((upstream) => !upstream.isSameRepository), inherited };
  };
  return new Map(await Promise.all(goalIds.map(async (id) => [id, await upstreamsOf(id)] as const)));
}

/** The upstreams of a goal that keep its wave from being declared: the commits it takes from other repositories are fixed then. */
export function holdingDeclaration({ elsewhere }: GoalUpstreams): WaveUpstream[] {
  return upstreamsHolding("start", elsewhere);
}

/** The upstreams in other repositories that have a wave, with that wave. */
export function elsewhereWithWave(upstreams: readonly WaveUpstream[]): (WaveUpstream & { wave: WaveFold })[] {
  return upstreams.filter((upstream): upstream is WaveUpstream & { wave: WaveFold } => !upstream.isSameRepository && upstream.wave !== null);
}

/** The newer of two commits of `repo`: the one the other is an ancestor of; throws when they diverged. */
async function newerCommit(repo: string, first: string, second: string): Promise<string> {
  if (await isAncestor(runCommand, repo, first, second)) return second;
  if (await isAncestor(runCommand, repo, second, first)) return first;
  throw new FactoryError("failed", `${repo}: the dependency commits ${first} and ${second} diverged, neither is newer`);
}

/**
 * The dependencies of a new wave of the plan store `store`, whose goals wait for `goals`: per other repository, the
 * newest of the store's current dependency, the merged commits of the upstreams there and what the waves they build on
 * in their own repository depend on: their code, which the wave gets, needs those.
 */
export async function waveDependencies(store: string, goals: readonly GoalUpstreams[]): Promise<WaveDependency[]> {
  const commits = new Map<string, string>();
  const merged = elsewhereWithWave(goals.flatMap((goal) => goal.elsewhere)).map(({ wave }) => ({ repo: wave.repo, commit: wave.merge?.to }));
  for (const { repo, commit } of [...(await storeDependencies(store)), ...goals.flatMap((goal) => goal.inherited), ...merged]) {
    // A merged wave without a merge record has no commit to provide.
    if (commit === undefined) continue;
    const known = commits.get(repo);
    commits.set(repo, known === undefined ? commit : await newerCommit(repo, known, commit));
  }
  return [...commits].map(([repo, commit]) => ({ repo, commit }));
}

/**
 * `waveDependencies` of a wave `waves.start` declares by hand for the goals `goalIds`; refused while an upstream in another
 * repository holds its declaration. Undefined when `store` is no plan store, which the declaration refuses.
 */
export async function dependenciesByHand(store: string, goalIds: readonly string[]): Promise<WaveDependency[] | undefined> {
  const state = await readPlanState(store);
  if (state === null) return undefined;
  const specifications = await requireBrainstorm(state.brainstormRepo).logs.specification.state();
  const goals = [...(await goalUpstreams(state, goalIds, linksByGoal(specifications))).values()];
  const holding = goals.flatMap(holdingDeclaration);
  if (holding.length > 0) {
    const names = [...new Set(holding.map(upstreamText))].join("; ");
    throw new FactoryError("refused", `waves.start: the wave takes the code of another repository when it is declared, which has not merged: ${names}. The plan declares it once it has`);
  }
  return waveDependencies(store, goals);
}

/** The name of the plan store of `planName` in `repo`. */
export const storeOf = (repo: string, planName: string) => `${basename(repo)}/${planName}`;

/**
 * The branch the plan's store in `repo` starts from and lands on: in the brainstorm's repository the plan's stored
 * target; without one, and in any other repository, the branch checked out.
 */
export async function storeTarget({ brainstormRepo, plan }: Pick<ApprovedPlan, "brainstormRepo" | "plan">, repo: string): Promise<string> {
  // A plan written before the field has none.
  const storedTarget = repo === brainstormRepo ? (plan.target as string | undefined) : undefined;
  return storedTarget || checkedOutBranch(runCommand, repo);
}

/** Throws unless the central branch `planName` may be created in `repo`, off `target`. */
async function requireCentralBranchFree(repo: string, planName: string, target: string): Promise<void> {
  if (await localBranchExists(repo, planName)) throw new FactoryError("refused", `${repo} has a branch ${planName} already`);
  await requireTarget(repo, target);
}

/** Throws unless the approved plan may start: every refusal is checked before anything is created. */
export async function requireStartable(planName: string, approved: ApprovedPlan): Promise<void> {
  const refused = (message: string) => new FactoryError("refused", `the plan ${planName} ${message}`);
  if (RESERVED_PLAN_NAMES.includes(planName)) throw new FactoryError("invalid", `the plan name ${planName} is reserved; choose another`);
  const { specifications, openQuestions, missingLinks } = approved;
  if (specifications.length === 0) throw refused("has no specification");
  if (openQuestions.length > 0) throw refused(`has open questions: ${openQuestions.map((question) => `${question.id} (${question.title})`).join(", ")}`);
  if (missingLinks.length > 0) throw refused(`has specifications linking to ${missingLinks.join(", ")}, which name no live brainstorm record`);
  const unconventional = specifications.filter((specification) => !isConventionalTitle(specification.title));
  if (unconventional.length > 0) {
    const named = unconventional.map((specification) => `${specification.id} (${JSON.stringify(specification.title)})`).join(", ");
    throw new FactoryError("invalid", `the plan ${planName}: the titles of ${named} are no conventional commit titles like "feat: text"`);
  }
  const cycle = buildsOnCycle(specifications);
  if (cycle !== null) throw refused(`has specifications building on each other in a cycle: ${cycle.join(" -> ")}`);
  const factoryPlans = approved.plan.factory_plans as string[];
  for (const repo of new Set(specifications.map((specification) => specification.repo))) {
    const store = storeOf(repo, planName);
    if (factoryPlans.includes(store)) continue;
    if ((await ls(store)) !== null) throw refused(`needs the store ${store}, which exists and is no store of this plan`);
    await requireCentralBranchFree(repo, planName, await storeTarget(approved, repo));
  }
}
