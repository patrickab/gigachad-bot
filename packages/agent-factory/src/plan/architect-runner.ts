/**
 * `bun architect-runner.ts <store> <origin or "">`: the architect's detached runner, the main of its job
 * (`architectJob`, `src/base/job.ts`): `startArchitect` spawns it holding the lock, `runJob` gives it up at exit.
 * - Runs one turn while the store's architect is pending; a failed turn ends it, the next approval write starts it again
 * - Hands `runArchitect` what lies above plan: the plan's document (`views/plan-answer.ts`) and the graph of open plans
 *   as an agent reads `graph.get` (`actions/factory-tool.ts`)
 * - After a done turn it runs the plan's approval (`startApprovedPlan`), which declares the waves that waited for it
 */
import { architectJob, architectPending, runArchitect } from "./architect.ts";
import { planAnswer, planMarkdown } from "../views/plan-answer.ts";
import { actionView } from "../actions/factory-tool.ts";
import { requireBrainstorm } from "./brainstorm.ts";
import { readGraph } from "./graph.ts";
import { planNameOf } from "../wave/wave-store.ts";
import { startApprovedPlan } from "./plan-approval.ts";
import { readPlanState } from "./plan-state.ts";
import { runJob } from "../base/job.ts";

export async function runArchitectJob(store: string, origin: string | null): Promise<void> {
  if (!(await architectPending(store))) return;
  const plan = await readPlanState(store);
  if (plan === null) throw new Error(`the store ${store} has no plan record`);
  const planDocument = planMarkdown(await planAnswer(store));
  const openGraph = actionView("graph.get", {}, await readGraph(requireBrainstorm(plan.brainstormRepo))).text;
  const input = { plan: store, repo: plan.repo, branch: plan.branch, planDocument, openGraph, origin };
  const error = await runArchitect(input, (text) => console.error(text));
  if (error !== null) throw new Error(`the architect failed: ${error}`);
  await startApprovedPlan(plan.brainstormRepo, planNameOf(store), { origin: origin ?? undefined, env: process.env });
}

if (import.meta.main) {
  const [store, origin] = process.argv.slice(2) as [string, string];
  await runJob(architectJob, store, () => runArchitectJob(store, origin || null));
}
