/**
 * The architect's receiver check of `architect_done`: it refuses a blank decision, a contract the plan's store does not
 * hold, a missing or invalid commit message of the plan, a blank or repeated path of `reads` and a goal conflict that
 * names no specification of the repository's brainstorm. An accepted call names the paths of `reads` the plan's central
 * branch lacks.
 */
import { ARCHITECT_DONE, type ArchitectDone } from "agent-definitions/contracts";
import { checkOf } from "../agents/hand-over.ts";
import { newPathsOf, requireReads } from "../agents/reads.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { FactoryError } from "../base/util.ts";
import { requireLandingCommit } from "../task/commitmsg.ts";
import { contractKind } from "../wave/contracts.ts";
import { decisionEntries } from "../wave/orchestration-closing.ts";
import { requireBrainstorm } from "./brainstorm.ts";
import { readPlanState } from "./plan-state.ts";
import type { PlanState } from "../answers.ts";

export const checkArchitectDone = checkOf(ARCHITECT_DONE, async ({ decisions, specifications, commit, goal_conflicts = [] }, { values }) => {
  decisionEntries(decisions, ARCHITECT_DONE.name);
  const store = values[AGENT_VALUE.architectPlan]!;
  for (const [index, { provides, consumes, reads = [] }] of specifications.entries()) {
    requireReads(reads, `${ARCHITECT_DONE.name}: specifications[${index}].reads`);
    for (const name of [...provides, ...consumes]) {
      if ((await contractKind(store, name)) === null) throw new FactoryError("invalid", `${ARCHITECT_DONE.name}: the store ${store} has no contract ${name}; write it with contract_write first`);
    }
  }
  if (commit === undefined) throw new FactoryError("invalid", `${ARCHITECT_DONE.name}: commit is missing; give the title and body of the commit that lands the plan`);
  requireLandingCommit(`${ARCHITECT_DONE.name}: commit`, commit);
  if (goal_conflicts.length > 0) await requireKnownGoals(store, goal_conflicts);
  const readPaths = specifications.flatMap(({ reads = [] }) => reads.map(({ path }) => path));
  return noteNewPaths(store, readPaths);
});

/** Names those of `paths` that the central branch of the plan store lacks; nothing when it holds them all. */
async function noteNewPaths(store: string, paths: string[]): Promise<string | void> {
  if (paths.length === 0) return;
  const { repo, branch } = await requirePlanState(store);
  const newPaths = await newPathsOf(repo, branch, paths);
  if (newPaths.length > 0) return `These paths of reads do not exist on the plan's central branch and count as new: ${newPaths.join(", ")}`;
}

async function requirePlanState(store: string): Promise<PlanState> {
  const plan = await readPlanState(store);
  if (plan === null) throw new FactoryError("not_found", `${ARCHITECT_DONE.name}: ${store} is no plan store`);
  return plan;
}

/** Each goal of `conflicts` is a specification of the brainstorm the plan store belongs to. */
async function requireKnownGoals(store: string, conflicts: NonNullable<ArchitectDone["goal_conflicts"]>): Promise<void> {
  const { brainstormRepo } = await requirePlanState(store);
  const specifications = await requireBrainstorm(brainstormRepo).logs.specification.state();
  const knownIds = new Set(specifications.map(({ id }) => id));
  const unknownGoals = conflicts.flatMap(({ goals }, conflictIndex) =>
    goals.flatMap((goal, goalIndex) => (knownIds.has(goal) ? [] : [`goal_conflicts.${conflictIndex}.goals.${goalIndex}: ${goal} is no specification of the repository's brainstorm`])),
  );
  if (unknownGoals.length > 0) throw new FactoryError("invalid", unknownGoals.join("; "));
}
