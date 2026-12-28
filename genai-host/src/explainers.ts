/** Asks the agent factory to run its finding explainer, the agent that checks and explains reported findings. */
import { runFactoryCli } from "./factoryCli.ts";

/** Requests a clean-up of all open findings of `directory`'s repository; throws `FactoryCliError` when it did not start. */
export async function startCleanUp(directory: string): Promise<void> {
  await runFactoryCli("explainers.cleanUp", { repo: directory });
}

/** Has the explainer of `directory`'s repository look for waiting findings; a failure is logged, never thrown. */
export async function wakeExplainer(directory: string): Promise<void> {
  try {
    await runFactoryCli("explainers.wake", { repo: directory });
  } catch (error) {
    console.warn(`explainers.wake for ${directory} failed`, error);
  }
}
