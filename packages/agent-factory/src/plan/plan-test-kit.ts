/**
 * What the tests of plans share: a repository a plan can be started in, and a plan that has started, written by hand.
 *
 * - `repoOnMain` and `registeredRepoOnMain` build in the wave fixture (`useWaveFixture`) and set up its home too: the
 *   memory-store root and the models file, which that fixture leaves out. In the core fixture `registeredRepo` of
 *   `actions/actions-test-kit.ts` is their counterpart
 * - `startPlanByHand` and `recordPlanStores` read no fixture: they take the repository whose brainstorm holds the plan
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { git } from "../base/base-test-kit.ts";
import { loadDefaults } from "../base/settings.ts";
import { callAction } from "../core.ts";
import { caseDir, commit } from "../wave/wave-test-kit.ts";
import { openBrainstorm } from "./brainstorm.ts";
import { appendPlanEvent } from "./plan-state.ts";

export const FACTORY_YAML = "gates: []\n";

/** A new, unregistered repository `name` of the case, factory.yaml `config` committed on its `main`. */
export function repoOnMain(name = "repo", config = FACTORY_YAML): string {
  process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
  const factoryHome = join(caseDir, "agent", "factory");
  mkdirSync(factoryHome, { recursive: true });
  writeFileSync(join(factoryHome, "models.yaml"), Bun.YAML.stringify(Object.values(loadDefaults().models)));
  const repo = join(caseDir, name);
  mkdirSync(repo);
  git(repo, "init", "--quiet", "-b", "main");
  commit(repo, "factory.yaml", config, "init");
  return repo;
}

/** `repoOnMain`, registered with the factory. */
export async function registeredRepoOnMain(name?: string): Promise<string> {
  const repo = repoOnMain(name);
  await callAction("repos.add", {}, { cwd: repo });
  return repo;
}

/** Adds `stores` to those the plan record `planId` of the brainstorm names as started. */
export async function recordPlanStores(brainstormRepo: string, planId: string, ...stores: string[]): Promise<void> {
  const { plan } = (await openBrainstorm(brainstormRepo)).logs;
  const record = (await plan.get(planId))!;
  await plan.edit(planId, { factory_plans: [...record.factory_plans, ...stores] }, "factory", record.seq);
}

/**
 * Starts the plan record `planId` in `repo` without its approval: a store that is declared and recorded, with neither a
 * central branch nor a worktree of its own. Answers the store.
 */
export async function startPlanByHand(brainstormRepo: string, planId: string, repo = brainstormRepo): Promise<string> {
  const planName = (await (await openBrainstorm(brainstormRepo)).logs.plan.get(planId))!.plan_name;
  const store = `${basename(repo)}/${planName}`;
  await appendPlanEvent(store, { kind: "declared", repo, planName, branch: planName, worktree: repo, target: "main", brainstormRepo, origin: null });
  await recordPlanStores(brainstormRepo, planId, store);
  return store;
}
