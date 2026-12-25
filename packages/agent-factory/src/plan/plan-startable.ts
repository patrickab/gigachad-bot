/**
 * What decides whether an approved plan's start is refused: the approved plan as its start sees it
 * (`approvedSpecifications`) and every refusal of it (`requireStartable`), all checked before anything is created.
 * Read by the start itself (`plan-approval.ts`) and by a plan's standing (`plan-standing.ts`), so both judge alike.
 * - A repository is checked only while the plan's `factory_plans` does not name its store: what lies in a named one
 *   is the plan's own, also the central branch a cut-off start left, which `createPlanStore` replaces
 */
import { basename } from "node:path";
import type { Item } from "memory-store";
import type { GraphNode, PlanSpecification } from "../answers.ts";
import { checkedOutBranch } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { ls } from "../base/store.ts";
import { FactoryError } from "../base/util.ts";
import { isConventionalTitle } from "../task/commitmsg.ts";
import { localBranchExists, requireTarget } from "../task/launch.ts";
import { lookBrainstorm, type Brainstorm } from "./brainstorm.ts";
import { recordGraph } from "./brainstorm-graph.ts";
import { planSpecificationOf } from "./plan-store.ts";

const RESERVED_PLAN_NAMES = ["map", "brainstorm"];

/** One specification as approval sees it, with the ids of the plan's specifications it builds on and the supervisor's estimate. */
export type ApprovedSpecification = PlanSpecification & { buildsOn: string[]; estimate: string | null };
export type ApprovedPlan = { plan: Item; specifications: ApprovedSpecification[]; openQuestions: GraphNode[]; missingLinks: string[] };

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
  const specifications = await Promise.all(
    items.map(async (item) => {
      const specification = await planSpecificationOf(brainstorm, item);
      // A specification written before the estimate field has none.
      const estimate = (item.estimate as string | undefined) || null;
      return { ...specification, buildsOn: specification.from.filter((id) => specificationIds.has(id)), estimate };
    }),
  );
  return { plan, specifications, openQuestions, missingLinks };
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

/** The name of the plan store of `planName` in `repo`. */
export const storeOf = (repo: string, planName: string) => `${basename(repo)}/${planName}`;

/** Throws unless the central branch `planName` may be created in `repo`, off the branch checked out there. */
async function requireCentralBranchFree(repo: string, planName: string): Promise<void> {
  if (await localBranchExists(repo, planName)) throw new FactoryError("refused", `${repo} has a branch ${planName} already`);
  await requireTarget(repo, await checkedOutBranch(runCommand, repo));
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
    await requireCentralBranchFree(repo, planName);
  }
}
