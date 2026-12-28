/** Finds the brainstorm record a plan store belongs to. */
import type { Item } from "memory-store";
import { FactoryError } from "../base/util.ts";
import type { Brainstorm } from "./brainstorm.ts";
import { planRecordOf } from "./plan-store.ts";
import { readPlanState } from "./plan-state.ts";

/** The plan record of the plan store `plan` and its brainstorm; null when the store is no plan. */
export async function storePlanRecord(plan: string): Promise<{ brainstorm: Brainstorm; record: Item } | null> {
  const planState = await readPlanState(plan);
  if (planState === null) return null;
  try {
    return await planRecordOf(planState);
  } catch (error) {
    if (error instanceof FactoryError && error.code === "not_found") return null;
    throw error;
  }
}
