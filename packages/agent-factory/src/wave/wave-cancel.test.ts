/**
 * `waves.cancel` (`wave-cancel.ts`) on a plan's wave: the plan stage the woken runner runs, over real git repos.
 */
import { afterEach, describe, expect, mock, spyOn, test } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import type { PlanState, WaveStage, WaveView } from "../answers.ts";
import { callAction } from "../core.ts";
import { isPlanLanded } from "../plan/plan-store.ts";
import { git, until } from "../base/base-test-kit.ts";
import { approvedPlanStore, useCoreFixture } from "../task/core-test-kit.ts";
import { registeredRepo } from "../actions/actions-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import * as waveStore from "./wave-store.ts";
import { appendWaveEvent, createWave, planNameOf } from "./wave-store.ts";

useInProcessRunners();
useCoreFixture();
afterEach(() => mock.restore());

describe("waves.cancel of a plan's last open wave", () => {
  async function planWave(plan: PlanState, name: string, stage: WaveStage, specifications: string[]): Promise<string> {
    const id = crypto.randomUUID();
    const base = git(plan.repo, "rev-parse", plan.branch);
    const tag = `${planNameOf(plan.plan)}/${name}`;
    await createWave({ id, repo: plan.repo, tag, plan: plan.plan, specifications, title: "feat: w", request: "r", branch: `${plan.branch}-${name}`, target: plan.branch, base, origin: null, createdAt: new Date().toISOString(), overrides: {} });
    await appendWaveEvent(id, { kind: "stage", stage, reason: stage === "blocked" ? "gates" : null });
    return id;
  }

  /** A plan with committed work whose one specification is merged, and a blocked wave beside it. */
  async function planWithBlockedWave(): Promise<{ plan: PlanState; blockedWave: string }> {
    const { plan, specificationIds } = await approvedPlanStore(await registeredRepo(), [{ title: "feat: a", requirements: ["REQ a"] }]);
    writeFileSync(join(plan.worktree, "planned.txt"), "planned\n");
    git(plan.worktree, "add", "planned.txt");
    git(plan.worktree, "commit", "-qm", "feat: planned");
    await planWave(plan, "w1", "merged", specificationIds);
    return { plan, blockedWave: await planWave(plan, "w2", "blocked", []) };
  }

  const cancel = async (id: string) => ((await callAction("waves.cancel", { id })) as { wave: WaveView }).wave;

  test("the plan lands once its specifications are merged", async () => {
    const { plan, blockedWave } = await planWithBlockedWave();
    expect((await cancel(blockedWave)).stage).toBe("cancelled");
    await until(() => isPlanLanded(plan.plan), 30_000);
    expect(git(plan.repo, "show", `${plan.target}:planned.txt`)).toBe("planned");
  }, 60_000);

  test("it answers the cancelled wave also when its runner cannot be woken", async () => {
    const { blockedWave } = await planWithBlockedWave();
    const poke = spyOn(waveStore, "pokeWave").mockRejectedValue(new Error("no runner"));
    expect((await cancel(blockedWave)).stage).toBe("cancelled");
    expect(poke).toHaveBeenCalled();
  });
});
