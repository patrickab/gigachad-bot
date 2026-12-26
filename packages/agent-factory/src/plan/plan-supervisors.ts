/**
 * Which session supervises a plan or a wave, and which plans are live: the one home of both rules. Reads only.
 * - A plan is supervised by the session its record names first
 * - A plan is live while it is neither landed nor cancelled (`planStatusOf`), drafts and parked ones included
 * - A wave is supervised by the supervisor of the plan that claims its store, else by the session that declared it
 * - An unreadable record or wave throws: it never reads as an ended plan
 * Consumes the plan records (`brainstorm.ts`), the plan stores and their waves. Provides the message pools
 * (`message-kinds.ts`), the planner's report and the takeover of older messages (`notify/`) their recipients.
 */
import type { Item } from "memory-store";
import type { WaveFold } from "../wave/wave-record.ts";
import { listWaves, planNameOf } from "../wave/wave-store.ts";
import { findBrainstorm, sessionsOf, type Brainstorm } from "./brainstorm.ts";
import { planStatusOf } from "./plan-standing.ts";
import { readPlanState } from "./plan-state.ts";

/** The session that supervises the plan: the one the factory starts it as. */
export const supervisorOf = (plan: Item): string | undefined => sessionsOf(plan)[0];

/** The plan records `session` supervises, in the order they were added. */
export async function supervisedPlans(brainstorm: Brainstorm, session: string): Promise<Item[]> {
  const plans: Item[] = await brainstorm.logs.plan.state();
  return plans.filter((plan) => supervisorOf(plan) === session);
}

/** Those of `plans`, records of `brainstorm`, that are neither landed nor cancelled, in the given order. */
export async function livePlans(brainstorm: Brainstorm, plans: readonly Item[]): Promise<Item[]> {
  if (plans.length === 0) return [];
  const specifications = await brainstorm.logs.specification.state();
  const isLive = async (plan: Item): Promise<boolean> => {
    const planName = String(plan.plan_name);
    const stores = plan.factory_plans as string[];
    const wavesOfStore = new Map(await Promise.all(stores.map(async (store) => [store, await listWaves({ plan: store })] as const)));
    const goals = specifications.filter((goal) => goal.plan_name === planName);
    const status = await planStatusOf(brainstorm, { planName, stores, specifications: goals }, wavesOfStore);
    return status !== "landed" && status !== "cancelled";
  };
  const areLive = await Promise.all(plans.map(isLive));
  return plans.filter((_, index) => areLive[index]);
}

/** The record of the plan that claims `store`, else the first one of its name: names are not unique. */
export function planOfStore(plans: readonly Item[], store: string): Item | undefined {
  const claiming = plans.find((plan) => (plan.factory_plans as string[]).includes(store));
  return claiming ?? plans.find((plan) => plan.plan_name === planNameOf(store));
}

/** Answers which session supervises a wave, null for none; one lookup reads each plan once. */
export function waveSupervisorLookup(): (wave: Pick<WaveFold, "plan" | "origin">) => Promise<string | null> {
  const supervisors = new Map<string, Promise<string | undefined>>();
  const plansOf = new Map<string, Promise<Item[]>>();

  const readSupervisor = async (store: string): Promise<string | undefined> => {
    const state = await readPlanState(store);
    const brainstorm = state === null ? null : findBrainstorm(state.brainstormRepo);
    if (brainstorm === null) return undefined;
    const plans = plansOf.get(brainstorm.repo) ?? brainstorm.logs.plan.state();
    plansOf.set(brainstorm.repo, plans);
    const plan = planOfStore(await plans, store);
    return plan && supervisorOf(plan);
  };

  return async ({ plan: store, origin }) => {
    if (store === null) return origin;
    const supervisor = supervisors.get(store) ?? readSupervisor(store);
    supervisors.set(store, supervisor);
    return (await supervisor) ?? origin;
  };
}
