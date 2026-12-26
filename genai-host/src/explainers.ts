/**
 * The finding explainer as genai-host reaches it (contracts finding-explainer, findings-explainer): agent-factory runs
 * it, genai-host only calls its actions through the factory's command line (`factoryCli.ts`).
 *
 * - Provides: `wakeExplainer`, for whoever stores a chat's finding report, and `startCleanUp`, for the user's
 *   clean-up button
 *
 * Invariant: waking never fails the report that was stored before it, while a clean-up that did not start throws.
 */
import { runFactoryCli } from "./factoryCli.ts";

/** Requests a clean-up of all open findings of `directory`'s repository; a `FactoryCliError` says why it did not. */
export async function startCleanUp(directory: string): Promise<void> {
  await runFactoryCli("explainers.cleanUp", { repo: directory });
}

/** Lets the explainer of `directory`'s repository look for waiting findings; a failure is logged, never thrown. */
export async function wakeExplainer(directory: string): Promise<void> {
  try {
    await runFactoryCli("explainers.wake", { repo: directory });
  } catch (error) {
    console.warn(`explainers.wake for ${directory} failed`, error);
  }
}
