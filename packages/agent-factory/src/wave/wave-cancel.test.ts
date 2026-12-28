/**
 * `waves.cancel` (`wave-cancel.ts`) on a plan's wave: the plan stage the woken runner runs, and what becomes of the waves
 * linked to it, over real git repos.
 */
import { afterEach, describe, expect, mock, spyOn, test } from "bun:test";
import { existsSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { PlanState, WaveStage, WaveView } from "../answers.ts";
import { callAction } from "../core.ts";
import { createPlanStore, isPlanLanded } from "../plan/plan-store.ts";
import { git, until } from "../base/base-test-kit.ts";
import { approvedPlanStore, useCoreFixture } from "../task/core-test-kit.ts";
import { registeredRepo } from "../actions/actions-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { addGoal, goalWave, setBuilt } from "./wave-test-kit.ts";
import * as waveStore from "./wave-store.ts";
import { appendWaveEvent, createWave, planNameOf, pokeWave, readWave } from "./wave-store.ts";

useInProcessRunners();
useCoreFixture();
afterEach(() => mock.restore());

test("a cancelled upstream leaves the waves linked to it their work and tells their supervisor once; a new wave of its goal lets them go on", async () => {
  const repo = await registeredRepo();
  for (const name of ["p", "q"]) await createPlanStore(repo, name, repo, undefined);
  const upstreamGoal = await addGoal(repo, "q");
  const linkedGoal = () => addGoal(repo, "p", [upstreamGoal]);
  const cancelled = await goalWave(repo, "q", "w1", [upstreamGoal]);
  const queued = await goalWave(repo, "p", "queued", [await linkedGoal()], { isQueued: true });
  const running = await goalWave(repo, "p", "running", [await linkedGoal()]);
  const work = git(repo, "rev-parse", "p-running");
  const notesOf = async (id: string) => (await readWave(id)).events.filter((event) => event.kind === "note" && event.by === "upstream");
  const stageOf = async (id: string) => (await readWave(id)).fold.stage;

  await callAction("waves.cancel", { id: cancelled });
  await pokeWave(queued);
  await pokeWave(running);
  await until(async () => !existsSync(waveStore.wavePokePath(queued)) && !existsSync(waveStore.wavePokePath(running)));
  expect([await stageOf(queued), await stageOf(running), git(repo, "rev-parse", "p-running")]).toEqual(["queued", "building", work]);
  for (const id of [queued, running]) expect(await notesOf(id)).toHaveLength(1);

  const replacement = await goalWave(repo, "q", "w2", [upstreamGoal]);
  await setBuilt(replacement);
  await pokeWave(replacement);
  const holds = (branch: string) => git(repo, "merge-base", branch, "q-w2") === git(repo, "rev-parse", "q-w2");
  await until(async () => (await stageOf(queued)) === "building" && holds("p-queued") && holds("p-running"), 30_000);
  for (const id of [queued, running]) expect(await notesOf(id)).toHaveLength(1);
}, 60_000);

describe("waves.cancel of a wave whose branch an earlier release's conflict task moved", () => {
  /** A wave whose central branch sits on the target's tip, where that task's conflict moved it from `head`. */
  async function movedWave(): Promise<{ id: string; repo: string; head: string }> {
    const repo = await registeredRepo();
    const head = git(repo, "rev-parse", "main");
    git(repo, "commit", "-q", "--allow-empty", "-m", "feat: the target's");
    const onto = git(repo, "rev-parse", "main");
    git(repo, "branch", "main-w", onto);
    const id = crypto.randomUUID();
    await createWave({ id, repo, tag: "w", plan: null, title: "feat: w", request: "r", branch: "main-w", target: "main", base: head, origin: null, createdAt: new Date().toISOString(), overrides: {} });
    await appendWaveEvent(id, { kind: "conflict", key: "fix-1", phase: "review", head, onto, files: [] });
    return { id, repo, head };
  }

  test("with that branch checked out in a worktree, it answers a failure that names the branch", async () => {
    const { id, repo } = await movedWave();
    git(repo, "worktree", "add", "-q", `${repo}-elsewhere`, "main-w");

    await expect(callAction("waves.cancel", { id })).rejects.toMatchObject({ code: "failed", message: expect.stringContaining("main-w") });
    expect((await readWave(id)).fold.stage).toBe("cancelled");
  });

  test("with the branch put back, it cancels without a failure", async () => {
    const { id, repo, head } = await movedWave();

    await callAction("waves.cancel", { id });

    expect(git(repo, "rev-parse", "main-w")).toBe(head);
  });
});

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
