/**
 * A plan's landing by `plans.finish` (`plan-landing.ts`): what refuses it, what stops it, its fix waves, what it records of
 * its commits, and how one whose process was killed is finished, over real git repos.
 */
import { describe, expect, test } from "bun:test";
import { appendFileSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { expectError, factoryGit, git, until } from "../base/base-test-kit.ts";
import { approvedPlanStore, caseDir, fakeRecord, PLAN_COMMIT, recordById, stateEntry, TASK_ENTRY, useCoreFixture } from "../task/core-test-kit.ts";
import { factoryHome } from "../base/home.ts";
import { readLandedCommit } from "../base/landed-commits.ts";
import { orchestratorHome } from "../wave/orchestrator-session.ts";
import { writeStartedTask } from "../wave/wave-test-kit.ts";
import { sessionFile } from "../agents/agent-runs.ts";
import { DEFAULT_PROTECTED, parseFactoryConfig } from "../base/config.ts";
import { runCommand } from "../base/run.ts";
import { mergeTask } from "../task/merge.ts";
import { getWave, registeredRepo } from "../actions/actions-test-kit.ts";
import type { PlanState, WaveStage } from "../answers.ts";
import { callAction } from "../core.ts";
import { PLAN_FIX_WAVES } from "./plan-landing.ts";
import { taskMarkdown } from "../task/task-shape.ts";
import { planNameOf } from "../wave/wave-store.ts";
import { proofsOfCommit } from "../central-worktree/central.ts";
import { recordProof } from "../central-worktree/central-test-kit.ts";
import { openBrainstorm } from "./brainstorm.ts";
import { ownerNotesPath } from "./owner-notes.ts";
import { readLandingIntent, readPlanState, runDir } from "./plan-state.ts";
import { isPlanLanded, isPlanLanding } from "./plan-store.ts";
import { recordPlanStores } from "./plan-test-kit.ts";
import { appendWaveEvent, createWave, listWaves, pokeWave, readWave } from "../wave/wave-store.ts";
import { useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";
import * as waveKit from "../wave/wave-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { syncMovedTarget } from "../workspace/target-moved-runner.ts";

useInProcessAgents();
const runners = useInProcessRunners();
useCoreFixture();

describe("plans.finish on a landing stop", () => {
  const commit = (cwd: string, file: string, text: string) => waveKit.commit(cwd, file, text, `feat: ${file}`);
  /** A wave of `plan` tagged `<plan name>/<name>` that rests in `stage`; `resolves`: declared for the plan's conflict with that commit; `goal`: what it serves. */
  const endedWave = async (plan: PlanState, name: string, stage: WaveStage, resolves?: string, goal?: string) => {
    const id = crypto.randomUUID();
    const base = git(plan.repo, "rev-parse", plan.branch);
    const tag = `${planNameOf(plan.plan)}/${name}`;
    await createWave(waveKit.declaration(id, { repo: plan.repo, tag, plan: plan.plan, title: `feat: ${name}`, branch: `${plan.branch}-${name}`, target: plan.branch, base, origin: null, createdAt: new Date().toISOString() }));
    if (goal !== undefined) await appendWaveEvent(id, { kind: "update", specifications: [goal] });
    if (resolves !== undefined) {
      await appendWaveEvent(id, { kind: "conflict", phase: "sync", key: "fix", head: base, onto: resolves, files: ["a.txt"], from: { kind: "target" } });
      await appendWaveEvent(id, { kind: "tasks", tasks: [{ key: "fix", title: "fix: a", request: "r", after: [], id: crypto.randomUUID() }] });
    }
    await appendWaveEvent(id, { kind: "stage", stage, reason: null });
    return id;
  };
  /** Commits `<name>.txt` for a wave and merges it into the plan's branch with a merge commit, recorded at `at`; answers that commit and the wave. */
  const mergedWave = async (plan: PlanState, name: string, { goal, at = new Date().toISOString() }: { goal?: string; at?: string } = {}) => {
    const id = await endedWave(plan, name, "merged", undefined, goal);
    const from = headOf(plan, plan.branch);
    const work = commit(plan.worktree, `${name}.txt`, `${name}\n`);
    const to = git(plan.repo, "commit-tree", `${work}^{tree}`, "-p", from, "-p", work, "-m", `merge ${name}`);
    git(plan.worktree, "reset", "--quiet", "--hard", to);
    await appendWaveEvent(id, { kind: "changelog", text: `- ENTRY-${name}` });
    await appendWaveEvent(id, { at, kind: "merge", from, to, subjects: [`feat: ${name}.txt`] });
    return { id, to };
  };
  /** The titles plain git shows of the plan's target since `before`, the newest first. */
  const titlesSince = (plan: PlanState, before: string) => git(plan.repo, "log", "--topo-order", "--format=%s", `${before}..${plan.target}`).split("\n");
  const finish = (plan: PlanState) => callAction("plans.finish", { plan: plan.plan }, { cwd: plan.repo }) as Promise<{ commit: string; alreadyLanded?: boolean; proof?: string; checkoutCollides?: string[]; fixWave?: { id: string; tag: string } }>;
  const fixWavesOf = async (plan: PlanState) => (await listWaves({ repo: plan.repo })).filter((wave) => wave.declaration.tag.startsWith(`${planNameOf(plan.plan)}/fix-`) && wave.fold.stage !== "cancelled");
  const fixRequestOf = async (plan: PlanState) => taskMarkdown((await fixWavesOf(plan))[0].fold.tasks[0]);
  const headOf = (plan: PlanState, ref: string) => git(plan.repo, "rev-parse", ref);

  /** A plan with one merged wave whose central branch and target both changed `a.txt`. */
  async function conflictingPlan(): Promise<PlanState> {
    const { plan } = await approvedPlanStore(await registeredRepo());
    commit(plan.worktree, "a.txt", "planned\n");
    await endedWave(plan, "w1", "merged");
    commit(plan.repo, "a.txt", "landed\n");
    return plan;
  }

  /** Answers the fix wave without an error and the plan's landing failure names it. */
  async function expectFixWave(plan: PlanState, answer: { fixWave?: { tag: string } }): Promise<void> {
    const [fixWave] = await fixWavesOf(plan);
    expect(answer.fixWave?.tag).toBe(`${planNameOf(plan.plan)}/fix-1`);
    expect(fixWave.declaration.tag).toBe(answer.fixWave!.tag);
    expect(fixWave.fold.tasks.map((task) => task.key)).toEqual(["fix"]);
    expect((await readPlanState(plan.plan))!.landingFailure?.reason).toContain(answer.fixWave!.tag);
  }

  test("a plan with an open wave is refused: its merged work stays off the target, no landing is recorded", async () => {
    const { plan } = await approvedPlanStore(await registeredRepo());
    commit(plan.worktree, "planned.txt", "planned\n");
    await endedWave(plan, "w1", "merged");
    const openWave = await endedWave(plan, "w2", "merged");
    await appendWaveEvent(openWave, { kind: "stage", stage: "building", reason: null });
    const [centralBefore, targetBefore] = [headOf(plan, plan.branch), headOf(plan, plan.target)];
    await expectError(finish(plan), "refused");
    expect([headOf(plan, plan.branch), headOf(plan, plan.target)]).toEqual([centralBefore, targetBefore]);
    expect(await readPlanState(plan.plan)).toMatchObject({ landed: null, landingFailure: null });
  });

  test("a plan without a commit message is refused with nothing moved, its supervisor told once, and lands by itself with exactly the message once written", async () => {
    const { plan, planId } = await approvedPlanStore(await registeredRepo());
    await recordPlanStores(plan.repo, planId, plan.plan);
    const { logs } = await openBrainstorm(plan.repo);
    await logs.plan.edit(planId, { commit_title: "", commit_body: "" }, "user", (await logs.plan.get(planId))!.seq);
    commit(plan.worktree, "planned.txt", "planned\n");
    const mergedWave = await endedWave(plan, "w1", "merged");
    // Behind its target: a landing that went on would sync the central branch first.
    commit(plan.repo, "moved.txt", "moved\n");
    const tipsBefore = [headOf(plan, plan.branch), headOf(plan, plan.target)];

    await expect(finish(plan)).rejects.toMatchObject({ code: "refused", message: expect.stringContaining("commit_title") });
    await pokeWave(mergedWave);
    await runners.ended();
    await callAction("plans.start", { repo: plan.repo });
    await runners.ended();
    expect([headOf(plan, plan.branch), headOf(plan, plan.target)]).toEqual(tipsBefore);
    expect(await readPlanState(plan.plan)).toMatchObject({ landed: null, landingFailure: null });
    const notes = (await readWave(mergedWave)).events.filter((event) => event.kind === "note");
    expect(notes).toEqual([expect.objectContaining({ by: "plan_failed", text: expect.stringContaining(planId) })]);

    const { seq } = (await logs.plan.get(planId))!;
    await callAction("brainstorm.call", { repo: plan.repo, record: "plan", op: "edit", id: planId, based_on_seq: seq, data: PLAN_COMMIT }, { origin: "supervisor" });
    await until(() => isPlanLanded(plan.plan));
    expect(git(plan.repo, "show", "-s", "--format=%B", plan.target).trim()).toBe(`${PLAN_COMMIT.commit_title}\n\n${PLAN_COMMIT.commit_body}`);
  }, 60_000);

  test("finishing by hand is refused naming the wave and its plan while a link holds, and lands after the link is removed", async () => {
    const repo = await registeredRepo();
    const { logs } = await openBrainstorm(repo);
    /** A plan with one goal, served by a wave that rests in `stage`. */
    const planWithGoal = async (stage: WaveStage, after: string[]) => {
      const { plan } = await approvedPlanStore(repo);
      const goal = await logs.specification.add({ plan_name: planNameOf(plan.plan), title: "feat: w", today: [], requirements: ["REQ"], constraints: [], after }, "user");
      const wave = await endedWave(plan, "w1", stage);
      await appendWaveEvent(wave, { kind: "update", specifications: [goal.id] });
      return { plan, goal };
    };
    const upstream = await planWithGoal("blocked", []);
    const { plan, goal } = await planWithGoal("merged", [upstream.goal.id]);
    commit(plan.worktree, "planned.txt", "planned\n");
    const targetBefore = headOf(plan, plan.target);

    const upstreamName = planNameOf(upstream.plan.plan);
    await expect(finish(plan)).rejects.toMatchObject({ code: "refused", message: expect.stringContaining(`wave ${upstreamName}/w1 of plan ${upstreamName}`) });
    expect(headOf(plan, plan.target)).toBe(targetBefore);
    expect(await readPlanState(plan.plan)).toMatchObject({ landed: null, landingFailure: null });

    await logs.specification.edit(goal.id, { after: [] }, "user", goal.seq);
    await finish(plan);
    expect(await isPlanLanded(plan.plan)).toBe(true);
  });

  /** The started task of the plan's first fix wave. */
  async function fixTaskOf(plan: PlanState) {
    const { id } = (await fixWavesOf(plan))[0].declaration;
    await until(async () => (await getWave(id)).tasks[0].state === "blocked");
    return recordById((await readWave(id)).fold.tasks[0].id);
  }

  /** Plays the coder of the plan's first fix wave: `a.txt` becomes `text`, the task merges and the wave's runner goes on. */
  async function resolveFixWave(plan: PlanState, text: string): Promise<void> {
    const [{ fold }] = await fixWavesOf(plan);
    const task = await fixTaskOf(plan);
    const start = headOf(plan, task.branch);
    const folder = join(caseDir, "resolving");
    git(plan.repo, "worktree", "add", "--quiet", "-b", "resolving", folder, start);
    writeFileSync(join(folder, "a.txt"), text);
    const { result } = await mergeTask({
      recordAs: { kind: "merge", wave: fold.id, plan: plan.plan, task: "fix" },
      exec: runCommand,
      cleanup: runCommand,
      root: folder,
      round: 1,
      task: { title: task.title, request: "r", settings: { branch: fold.branch, maxRounds: 1 }, branch: "resolving", mainBranch: fold.branch, baseSha: start, mergesIn: fold.conflicts[0].onto },
      config: { ...parseFactoryConfig(undefined), protected: DEFAULT_PROTECTED },
      lands: { kind: "committed-worktree", message: { title: task.title, body: "" } },
      gates: { kind: "none" },
      intent: () => undefined,
    });
    expect(result.kind).toBe("merged");
    appendFileSync((await sessionFile({ dir: task.sessionDir, id: task.sessionId }))!, `${JSON.stringify(stateEntry("done"))}\n`);
    await pokeWave(fold.id);
    await until(async () => (await readWave(fold.id)).fold.stage === "merged");
  }

  /** Whether `branch` holds `commit` for the factory. */
  const holds = async (plan: PlanState, branch: string, commit: string) => (await runCommand(["git", "merge-base", "--is-ancestor", commit, branch], { cwd: plan.repo })).exitCode === 0;

  test("a sync that conflicts declares one fix wave while no wave merged yet; its merge brings the target in and the plan lands", async () => {
    const { plan } = await approvedPlanStore(await registeredRepo());
    const centralBefore = commit(plan.worktree, "a.txt", "planned\n");
    const openWave = await endedWave(plan, "w1", "blocked");
    const targetTip = commit(plan.repo, "a.txt", "landed\n");

    for (let sync = 1; sync <= 2; sync++) await syncMovedTarget(plan.repo, plan.target);

    const fixWaves = await fixWavesOf(plan);
    expect(fixWaves.map(({ fold }) => fold.conflicts)).toMatchObject([[{ phase: "sync", key: "fix", head: centralBefore, onto: targetTip, files: ["a.txt"], from: { kind: "target" } }]]);
    const { branch: taskBranch } = await fixTaskOf(plan);
    expect(git(plan.repo, "show", `${taskBranch}:a.txt`)).toContain("<<<<<<<");
    expect(headOf(plan, plan.branch)).toBe(centralBefore);
    const { wave: another } = (await callAction("waves.start", { repo: plan.repo, tag: `${planNameOf(plan.plan)}/w2`, title: "feat: w2", request: "r", plan: plan.plan, tasks: [{ key: "a", title: "feat: a", request: "r" }] })) as { wave: { id: string } };
    await callAction("waves.cancel", { id: another.id });
    await appendWaveEvent(openWave, { kind: "stage", stage: "merged", reason: null });
    await expectError(finish(plan), "refused");

    await resolveFixWave(plan, "both\n");

    expect(await holds(plan, plan.branch, targetTip)).toBe(true);
    await until(() => isPlanLanded(plan.plan));
    expect(git(plan.repo, "show", `${plan.target}:a.txt`)).toBe("both");
    expect(await fixWavesOf(plan)).toHaveLength(1);
  }, 60_000);

  test("a target that conflicts anew while the fix wave works gets the next one once that wave merged, the plan's other wave still open", async () => {
    const { plan } = await approvedPlanStore(await registeredRepo());
    commit(plan.worktree, "a.txt", "planned\n");
    await endedWave(plan, "w1", "blocked");
    const targetTips: string[] = [];
    for (const text of ["landed\n", "landed again\n"]) {
      targetTips.push(commit(plan.repo, "a.txt", text));
      await syncMovedTarget(plan.repo, plan.target);
      expect(await fixWavesOf(plan)).toHaveLength(1);
    }
    await resolveFixWave(plan, "both\n");
    await until(async () => (await fixWavesOf(plan)).length === 2);
    expect((await fixWavesOf(plan)).map(({ fold }) => fold.conflicts[0].onto)).toEqual(targetTips);
  }, 60_000);

  test("a target that conflicts at the landing gets its fix wave there, central unmoved and without markers", async () => {
    const plan = await conflictingPlan();
    const [centralBefore, targetTip] = [headOf(plan, plan.branch), headOf(plan, plan.target)];
    const answer = await finish(plan);
    await expectFixWave(plan, answer);
    expect([answer.commit, headOf(plan, plan.branch)]).toEqual([centralBefore, centralBefore]);
    expect((await fixWavesOf(plan))[0].fold.conflicts.map((conflict) => conflict.onto)).toEqual([targetTip]);
  });

  test("a blocked fix wave of a conflict builds again on waves.retry, though the conflict still stands", async () => {
    const plan = await conflictingPlan();
    const { id } = (await finish(plan)).fixWave!;
    await fixTaskOf(plan);
    await appendWaveEvent(id, { kind: "stage", stage: "blocked", reason: "infra" });
    await callAction("waves.retry", { id });
    expect((await readWave(id)).fold.stage).toBe("building");
  });

  test("a cancelled fix wave is not declared again for the same target commit: the landing fails naming the conflict; a new commit gets one", async () => {
    const plan = await conflictingPlan();
    const { id } = (await finish(plan)).fixWave!;
    await callAction("waves.cancel", { id });
    await runners.ended();
    await syncMovedTarget(plan.repo, plan.target);
    await expectError(finish(plan), "failed");
    expect((await readPlanState(plan.plan))!.landingFailure?.reason).toContain("conflicts on a.txt");
    expect(await fixWavesOf(plan)).toEqual([]);

    commit(plan.repo, "b.txt", "landed\n");
    await syncMovedTarget(plan.repo, plan.target);
    expect((await fixWavesOf(plan)).map((wave) => wave.declaration.tag)).toEqual([`${planNameOf(plan.plan)}/fix-2`]);
  });

  test("a sync declares no fix wave for a plan whose waves were all cancelled", async () => {
    const { plan } = await approvedPlanStore(await registeredRepo());
    commit(plan.worktree, "a.txt", "planned\n");
    await endedWave(plan, "w1", "cancelled");
    commit(plan.repo, "a.txt", "landed\n");
    await syncMovedTarget(plan.repo, plan.target);
    expect(await fixWavesOf(plan)).toEqual([]);
  });

  test("conflicting uncommitted changes of the plan's central worktree are kept under their ref and merged onto the synced tip", async () => {
    const { plan } = await approvedPlanStore(await registeredRepo());
    commit(plan.worktree, "planned.txt", "planned\n");
    await endedWave(plan, "w1", "merged");
    writeFileSync(join(plan.worktree, "a.txt"), "uncommitted\n");
    const targetTip = commit(plan.repo, "a.txt", "landed\n");
    const answer = await finish(plan);
    await expectFixWave(plan, answer);
    const kept = headOf(plan, `refs/factory/plans/${planNameOf(plan.plan)}/worktree-1`);
    expect(git(plan.repo, "show", `${kept}:a.txt`)).toBe("uncommitted");
    expect(git(plan.worktree, "status", "--porcelain")).toBe("");
    const markers = headOf(plan, plan.branch);
    const synced = headOf(plan, `${markers}^`);
    expect(git(plan.repo, "rev-list", "--parents", "-n", "1", markers)).toBe(`${markers} ${synced}`);
    expect(headOf(plan, `${synced}^2`)).toBe(targetTip);
    expect(git(plan.repo, "show", `${markers}:a.txt`)).toContain("<<<<<<<");
  });

  const configOf = (mergeBatch: number, protectedGlob = "unused.txt") => `gates: []\nmerge_batch: ${mergeBatch}\nprotected: [${protectedGlob}]\n`;

  test.each([
    { stop: "a sync's conflict", isUncommitted: false, declare: (plan: PlanState) => syncMovedTarget(plan.repo, plan.target) },
    { stop: "a landing's conflict", isUncommitted: false, declare: finish },
    { stop: "uncommitted changes that do not apply at a landing", isUncommitted: true, declare: finish },
  ])("the fix wave of $stop reports to the plan's supervisor, not to the session its store was started for", async ({ isUncommitted, declare }) => {
    const { plan, planId } = await approvedPlanStore(await registeredRepo());
    const { logs } = await openBrainstorm(plan.repo);
    await logs.plan.edit(planId, { sessions: ["supervisor", "author"] }, "factory", (await logs.plan.get(planId))!.seq);
    if (isUncommitted) {
      commit(plan.worktree, "planned.txt", "planned\n");
      await endedWave(plan, "w1", "merged");
      writeFileSync(join(plan.worktree, "a.txt"), "uncommitted\n");
    } else {
      commit(plan.worktree, "a.txt", "planned\n");
      await endedWave(plan, "w1", "merged");
    }
    commit(plan.repo, "a.txt", "landed\n");
    await declare(plan);
    expect((await fixWavesOf(plan)).map(({ fold }) => fold.origin)).toEqual(["supervisor"]);
  });

  test("a target conflicting in factory.yaml too declares the fix wave on the plan's factory.yaml whole, its request naming every version", async () => {
    const plan = await conflictingPlan();
    const mergeBase = headOf(plan, `${plan.branch}^`);
    const centralBefore = commit(plan.worktree, "factory.yaml", configOf(2));
    const targetTip = commit(plan.repo, "factory.yaml", configOf(3));
    await expectFixWave(plan, await finish(plan));
    const { branch: taskBranch } = await fixTaskOf(plan);
    expect(git(plan.repo, "show", `${taskBranch}:factory.yaml`)).toBe(configOf(2).trim());
    expect(git(plan.repo, "show", `${taskBranch}:a.txt`)).toContain("<<<<<<<");
    const request = await fixRequestOf(plan);
    for (const version of [centralBefore, targetTip, mergeBase]) expect(request).toContain(`${version}:factory.yaml`);
  });

  test.each(["factory.yaml", "a.txt"])("a conflict in %s that the target protects fails the landing naming it, central unmoved, without a fix wave", async (file) => {
    const plan = await conflictingPlan();
    const centralBefore = commit(plan.worktree, "factory.yaml", configOf(2));
    commit(plan.repo, "factory.yaml", configOf(3, file));
    await expectError(finish(plan), "failed");
    expect((await readPlanState(plan.plan))!.landingFailure?.reason).toContain(`protects ${file}`);
    expect(headOf(plan, plan.branch)).toBe(centralBefore);
    expect(await fixWavesOf(plan)).toEqual([]);
  });

  /** A plan whose central worktree holds uncommitted changes of `a.txt` and `factory.yaml` that conflict with the target, which protects `protectedGlob`. */
  async function planWithUncommittedConfig(protectedGlob?: string): Promise<PlanState> {
    const { plan } = await approvedPlanStore(await registeredRepo());
    commit(plan.worktree, "planned.txt", "planned\n");
    await endedWave(plan, "w1", "merged");
    writeFileSync(join(plan.worktree, "a.txt"), "uncommitted\n");
    writeFileSync(join(plan.worktree, "factory.yaml"), configOf(2));
    commit(plan.repo, "a.txt", "landed\n");
    commit(plan.repo, "factory.yaml", configOf(3, protectedGlob));
    return plan;
  }

  test("an uncommitted factory.yaml that conflicts leaves the synced one whole on the fix wave's commit, its request naming the kept one", async () => {
    const plan = await planWithUncommittedConfig();
    await expectFixWave(plan, await finish(plan));
    expect(git(plan.repo, "show", `${plan.branch}:factory.yaml`)).toBe(configOf(3).trim());
    expect(git(plan.repo, "show", `${plan.branch}:a.txt`)).toContain("<<<<<<<");
    const kept = headOf(plan, `refs/factory/plans/${planNameOf(plan.plan)}/worktree-1`);
    expect(await fixRequestOf(plan)).toContain(`${kept}:factory.yaml`);
  });

  test("an uncommitted change that conflicts in a protected file fails the landing naming it, central and the change untouched", async () => {
    const plan = await planWithUncommittedConfig("factory.yaml");
    const centralBefore = headOf(plan, plan.branch);
    await expectError(finish(plan), "failed");
    expect((await readPlanState(plan.plan))!.landingFailure?.reason).toContain("protects factory.yaml");
    expect(headOf(plan, plan.branch)).toBe(centralBefore);
    expect(readFileSync(join(plan.worktree, "factory.yaml"), "utf8")).toBe(configOf(2));
    expect(await fixWavesOf(plan)).toEqual([]);
  });

  test("a tip whose proof failed starts the fix wave's task without a second proof once the proof's runner pokes the plan, central unmoved, also after more than PLAN_FIX_WAVES for conflicts", async () => {
    const repo = await registeredRepo();
    commit(repo, "factory.yaml", 'merge_gates:\n  - ["false"]\n');
    const { plan } = await approvedPlanStore(repo);
    commit(plan.worktree, "planned.txt", "planned\n");
    const conflictWaves = PLAN_FIX_WAVES + 1;
    for (let n = 1; n <= conflictWaves; n++) await endedWave(plan, `fix-${n}`, "merged", "0".repeat(39) + n);
    const mergedWave = await endedWave(plan, "w1", "merged");
    const tip = headOf(plan, plan.branch);
    expect(await finish(plan)).toHaveProperty("proof");
    // The failing proof pokes the ended wave, whose runner calls plans.finish again.
    await until(async () => (await readPlanState(plan.plan))!.landingFailure !== null, 60_000);
    const fixTag = `${planNameOf(plan.plan)}/fix-${conflictWaves + 1}`;
    const fixWave = (await fixWavesOf(plan)).find((wave) => wave.declaration.tag === fixTag)!;
    expect((await readPlanState(plan.plan))!.landingFailure?.reason).toContain(fixTag);
    expect(fixWave.fold.tasks.map((task) => task.key)).toEqual(["fix"]);
    await until(async () => (await readWave(fixWave.declaration.id)).fold.tasks[0].started, 60_000);
    expect(await proofsOfCommit(repo, tip)).toHaveLength(1);
    expect(headOf(plan, plan.branch)).toBe(tip);
    expect((await readWave(mergedWave)).events.filter((event) => event.kind === "note")).toEqual([]);
  });

  test("a landing colliding with uncommitted files of the owner's checkout waits, reports them once and lands once they are gone", async () => {
    const { plan } = await approvedPlanStore(await registeredRepo());
    commit(plan.worktree, "a.txt", "planned\n");
    const mergedWave = await endedWave(plan, "w1", "merged");
    writeFileSync(join(plan.repo, "a.txt"), "the owner's edit\n");
    const targetBefore = headOf(plan, plan.target);
    for (let attempt = 1; attempt <= 2; attempt++) expect((await finish(plan)).checkoutCollides).toEqual(["a.txt"]);
    expect(headOf(plan, plan.target)).toBe(targetBefore);
    expect(readFileSync(join(plan.repo, "a.txt"), "utf8")).toBe("the owner's edit\n");
    expect((await readPlanState(plan.plan))!.landingFailure).toBeNull();
    expect((await readWave(mergedWave)).events.filter((event) => event.kind === "note")).toHaveLength(1);
    git(plan.repo, "checkout", "a.txt");
    await finish(plan);
    expect(git(plan.repo, "show", `${plan.target}:a.txt`)).toBe("planned");
  });

  test("with plain git a landed plan is one commit per goal in merge order below one merge commit, the other waves' changes in the goal before them", async () => {
    const repo = await registeredRepo();
    commit(repo, "factory.yaml", "gates: []\nchangelog: true\n");
    const { plan } = await approvedPlanStore(repo);
    const ahead = await mergedWave(plan, "ahead");
    const one = await mergedWave(plan, "one", { goal: "specification-1" });
    // The target changed the goal's file otherwise, which the merge of the target resolved for the branch.
    commit(plan.repo, "target.txt", "target\n");
    commit(plan.repo, "one.txt", "target's one\n");
    git(plan.worktree, "merge", "--quiet", "--no-edit", "-X", "ours", plan.target);
    const between = await mergedWave(plan, "between");
    const two = await mergedWave(plan, "two", { goal: "specification-2" });
    const [before, tip] = [headOf(plan, plan.target), headOf(plan, plan.branch)];

    const { commit: landed } = await finish(plan);

    expect(titlesSince(plan, before)).toEqual([PLAN_COMMIT.commit_title, "feat: two", "feat: one"]);
    const [, goalTwo, goalOne] = git(plan.repo, "rev-list", "--topo-order", `${before}..${plan.target}`).split("\n");
    expect([landed, goalTwo, goalOne].map((commit) => git(plan.repo, "show", "-s", "--format=%P", commit))).toEqual([`${before} ${goalTwo}`, goalOne, before]);
    // A wave of an earlier release, without tasks or a handed-over message: its title alone.
    expect(git(plan.repo, "show", "-s", "--format=%B", goalOne).trim()).toBe("feat: one");
    expect(factoryGit(plan.repo, "show", "-s", "--format=%P", landed)).toBe(`${before} ${goalTwo} ${tip}`);

    const changedBy = (commit: string) => git(plan.repo, "diff", "--name-only", `${commit}^`, commit).split("\n");
    expect(changedBy(goalOne)).toEqual(["ahead.txt", "between.txt", "one.txt"]);
    expect(git(plan.repo, "show", `${goalOne}:one.txt`)).toBe("one");
    expect(changedBy(goalTwo)).toEqual(["two.txt"]);
    expect(headOf(plan, `${goalTwo}^{tree}`)).toBe(headOf(plan, `${tip}^{tree}`));
    const rendered = git(plan.repo, "diff", "--name-only", goalTwo, landed).split("\n");
    expect(rendered).toContain("CHANGELOG.md");
    expect(rendered.filter((path) => path !== "CHANGELOG.md" && !path.startsWith(".docs/"))).toEqual([]);

    const { markdown } = await callAction("repos.changelog", { repo: plan.repo });
    const namedCommits = markdown.split("\n## ").slice(1).map((entry) => [entry.match(/ENTRY-(\w+)/)?.[1], entry.match(/`(\w{8})`/)?.[1]]);
    const [shortOne, shortTwo] = [goalOne.slice(0, 8), goalTwo.slice(0, 8)];
    expect(namedCommits).toEqual([["two", shortTwo], ["between", shortOne], ["one", shortOne], ["ahead", shortOne]]);
    for (const { to } of [ahead, one, between, two]) expect(await holds(plan, plan.target, to)).toBe(true);
  });

  /** Declares the task `key` in the wave and starts it, its session resting in `state`; answers it as a coder of a landed commit. */
  async function startedTask(plan: PlanState, wave: string, key: string, state: "done" | "cancelled") {
    const task = { ...fakeRecord(crypto.randomUUID(), plan.repo), wave, plan: plan.plan };
    await appendWaveEvent(wave, { kind: "tasks", tasks: [{ key, title: `feat: ${key}`, request: "r", after: [], id: task.id }] });
    await writeStartedTask(task, key, [{ type: "session", version: 3, id: task.sessionId, cwd: plan.repo }, TASK_ENTRY, stateEntry(state)]);
    return { task: task.id, session: task.sessionId };
  }

  test("each commit of a landing leads to its waves, goals, orchestrator, coders and original commits", async () => {
    const repo = await registeredRepo();
    const { plan } = await approvedPlanStore(repo);
    /** A merged wave with one merged task and its one original commit. */
    const workedWave = async (name: string, goal?: string) => {
      const wave = await mergedWave(plan, name, { goal });
      const coder = await startedTask(plan, wave.id, name, "done");
      return { ...wave, coder, original: headOf(plan, `${wave.to}^2`) };
    };
    const ahead = await workedWave("ahead");
    const one = await workedWave("one", "specification-1");
    await startedTask(plan, one.id, "dropped", "cancelled");
    const between = await workedWave("between");
    await appendWaveEvent(between.id, { kind: "orchestrator_launch", agent: { tier: "big", model: "test/orchestrator", thinking: null } });
    const two = await workedWave("two", "specification-2");
    const before = headOf(plan, plan.target);

    const { commit: landed } = await finish(plan);

    const [, goalTwo, goalOne] = git(plan.repo, "rev-list", "--topo-order", `${before}..${plan.target}`).split("\n");
    const of = (waves: (typeof one)[]) => ({ waves: waves.map(({ id }) => id), coders: waves.map(({ coder }) => coder), originals: waves.map(({ original }) => original) });
    const common = { repo, target: plan.target, plan: plan.plan };
    expect(await readLandedCommit(repo, goalOne)).toMatchObject({
      ...common,
      ...of([one, ahead, between]),
      kind: "goal",
      goals: ["specification-1"],
      orchestrator: orchestratorHome(between.id).sessionId,
      originals: [ahead.original, one.original, between.original],
    });
    expect(await readLandedCommit(repo, goalTwo)).toMatchObject({ ...common, ...of([two]), kind: "goal", goals: ["specification-2"], orchestrator: null });
    expect(await readLandedCommit(repo, landed)).toMatchObject({
      ...common,
      kind: "plan",
      waves: [ahead, one, between, two].map(({ id }) => id),
      goals: ["specification-1", "specification-2"],
      orchestrator: null,
      coders: [],
      originals: [],
    });
    for (const { original } of [ahead, one, between, two]) expect(await holds(plan, plan.target, original)).toBe(true);
  });

  test("a landing that had to wait, one asked again and one after further waves make no goal commit twice", async () => {
    const { plan } = await approvedPlanStore(await registeredRepo());
    commit(plan.worktree, "a.txt", "planned\n");
    await mergedWave(plan, "one", { goal: "specification-1" });
    const before = headOf(plan, plan.target);
    writeFileSync(join(plan.repo, "a.txt"), "the owner's edit\n");
    expect((await finish(plan)).checkoutCollides).toEqual(["a.txt"]);
    git(plan.repo, "checkout", "a.txt");
    const { commit: landed } = await finish(plan);
    expect(await finish(plan)).toMatchObject({ commit: landed, alreadyLanded: true });
    expect(titlesSince(plan, before)).toEqual([PLAN_COMMIT.commit_title, "feat: one"]);

    // On top of its own original commits, the goal's lines changed further.
    commit(plan.worktree, "a.txt", "planned further\n");
    await mergedWave(plan, "two", { goal: "specification-2" });
    await finish(plan);
    expect(titlesSince(plan, landed)).toEqual([PLAN_COMMIT.commit_title, "feat: two"]);
    expect(git(plan.repo, "show", `${plan.target}:a.txt`)).toBe("planned further");
    expect(await fixWavesOf(plan)).toEqual([]);
  });

  test("a landing's changelog names each merged wave once with its goal's commit, in the order they merged", async () => {
    const { plan } = await approvedPlanStore(await registeredRepo());
    const before = headOf(plan, plan.target);
    const markdownOf = async () => (await callAction("repos.changelog", { repo: plan.repo })).markdown;
    // Its runner ended between the merge and its record, which a later one wrote.
    await mergedWave(plan, "w1", { goal: "specification-1", at: "2026-12-24T02:00:00.000Z" });
    await mergedWave(plan, "w2", { goal: "specification-2", at: "2026-12-24T01:00:00.000Z" });
    await appendWaveEvent(await endedWave(plan, "w3", "cancelled"), { kind: "changelog", text: "- ENTRY-w3" });
    await finish(plan);

    const markdown = await markdownOf();
    expect(markdown).not.toContain("ENTRY-w3");
    const [, lateCommit, earlyCommit] = git(plan.repo, "rev-list", "--topo-order", `${before}..${plan.target}`).split("\n");
    const [newest, oldest] = markdown.split("\n## ").slice(1);
    expect(newest).toContain("ENTRY-w2");
    expect(newest).toContain(lateCommit.slice(0, 8));
    expect(oldest).toContain("ENTRY-w1");
    expect(oldest).toContain(earlyCommit.slice(0, 8));

    await mergedWave(plan, "w4", { at: "2026-12-24T03:00:00.000Z" });
    const { commit: landed } = await finish(plan);
    expect((await markdownOf()).match(/ENTRY-w\d/g)).toEqual(["ENTRY-w4", "ENTRY-w2", "ENTRY-w1"]);
    expect((await markdownOf()).split("\n## ")[1]).toContain(landed.slice(0, 8));
  });

  test("a cancelled wave lands the plan again: its own commit stays a landing, one made by hand on the target is none", async () => {
    const { plan } = await approvedPlanStore(await registeredRepo());
    commit(plan.worktree, "planned.txt", "planned\n");
    await endedWave(plan, "w1", "merged");
    const { commit: landed } = await finish(plan);
    await endedWave(plan, "w2", "cancelled");
    await finish(plan);
    expect(await isPlanLanding(plan.repo, landed)).toBe(true);

    const madeByHand = commit(plan.repo, "by-hand.txt", "by hand\n");
    factoryGit(plan.worktree, "merge", "-q", "--ff-only", plan.target);
    for (const name of ["w3", "w4"]) {
      await endedWave(plan, name, "cancelled");
      await finish(plan);
      expect((await readPlanState(plan.plan))!.landed?.commit).toBe(madeByHand);
      expect(await isPlanLanded(plan.plan)).toBe(true);
      expect(await isPlanLanding(plan.repo, madeByHand)).toBe(false);
    }
  });

  test("a landed plan without a goal is one commit on its target and is recognised by its tip on the next look, also once its branch follows the target", async () => {
    const { plan } = await approvedPlanStore(await registeredRepo());
    const tip = commit(plan.worktree, "planned.txt", "planned\n");
    await endedWave(plan, "w1", "merged");
    const before = headOf(plan, plan.target);

    const { commit: landed } = await finish(plan);

    expect(git(plan.repo, "rev-list", "--parents", `${before}..${plan.target}`)).toBe(`${landed} ${before}`);
    expect(factoryGit(plan.repo, "show", "-s", "--format=%P", landed)).toBe(`${before} ${tip}`);
    expect(headOf(plan, plan.branch)).toBe(tip);
    expect(await finish(plan)).toMatchObject({ commit: landed, alreadyLanded: true });
    for (const name of ["w2", "w3"]) {
      await endedWave(plan, name, "cancelled");
      expect(await finish(plan)).toMatchObject({ commit: landed, alreadyLanded: true });
      expect((await readPlanState(plan.plan))!.landed).toMatchObject({ commit: landed });
      expect(await isPlanLanding(plan.repo, landed)).toBe(true);
      factoryGit(plan.worktree, "merge", "-q", "--ff-only", plan.target);
    }
    expect(headOf(plan, plan.target)).toBe(landed);
  });

  test("a plan whose files the target holds already lands with a commit once", async () => {
    const { plan } = await approvedPlanStore(await registeredRepo());
    commit(plan.worktree, "planned.txt", "planned\n");
    await endedWave(plan, "w1", "merged");
    commit(plan.repo, "planned.txt", "draft\n");
    const targetTip = commit(plan.repo, "planned.txt", "planned\n");
    const landings = () => readFileSync(join(runDir(plan.plan), "plan.jsonl"), "utf8").match(/"kind":"landed"/g);

    const { commit: landed } = await finish(plan);
    expect(await finish(plan)).toMatchObject({ commit: landed, alreadyLanded: true });

    expect(headOf(plan, plan.target)).toBe(landed);
    expect(factoryGit(plan.repo, "show", "-s", "--format=%P", landed)).toBe(`${targetTip} ${headOf(plan, plan.branch)}`);
    expect(landings()).toHaveLength(1);
    expect(await isPlanLanded(plan.plan)).toBe(true);
  });

  // The process that lands is the parent of an after_merge hook, and the parent of the git that runs a pre-push hook.
  // That git outlives it: the hook refuses the push, which would else go through behind the killed landing.
  const interruptions = [
    { at: "in its after_merge hook, before it is recorded", afterMerge: [["bash", "-c", "kill -9 $PPID"]], prePush: null },
    { at: "at its push, after it is recorded", afterMerge: [], prePush: '#!/bin/bash\nrm "$0"\nkill -9 $(ps -o ppid= -p $PPID)\nexit 1\n' },
  ];
  test.each(interruptions)("a landing killed $at is finished by the next plans.finish, each step once", async ({ afterMerge, prePush }) => {
    const repo = await registeredRepo();
    const hookRuns = join(caseDir, "after-land-runs");
    commit(repo, "factory.yaml", Bun.YAML.stringify({ gates: [], hooks: { after_merge: afterMerge, after_land: [["bash", "-c", `echo "$FACTORY_COMMIT" >> ${hookRuns}`]] } }));
    const { plan } = await approvedPlanStore(repo);
    const upstream = join(caseDir, "upstream.git");
    git(repo, "init", "--quiet", "--bare", upstream);
    git(repo, "remote", "add", "origin", upstream);
    git(repo, "push", "--quiet", "-u", "origin", plan.target);
    if (prePush !== null) writeFileSync(join(repo, ".git", "hooks", "pre-push"), prePush, { mode: 0o755 });
    // Only a change of a lockfile runs `hooks.after_merge`.
    const tip = commit(plan.worktree, "bun.lock", "{}\n");
    const wave = await endedWave(plan, "w1", "merged", undefined, "specification-1");
    const beforeLanding = headOf(plan, plan.target);
    const ownerNote = { audience: "owner", section: "can_do", text: "NOTE-w1" };
    await appendWaveEvent(wave, { kind: "orchestrated", deviations: [], decisions: [], owner_notes: [ownerNote] } as unknown as Parameters<typeof appendWaveEvent>[1]);

    const cli = join(import.meta.dir, "..", "cli.ts");
    const killed = Bun.spawnSync(["bun", cli, "plans.finish", JSON.stringify({ plan: plan.plan })], { cwd: repo, env: process.env });
    expect(killed.signalCode).toBe("SIGKILL");
    expect(git(upstream, "rev-parse", plan.target)).not.toBe(headOf(plan, plan.target));

    const intent = await readLandingIntent(plan.plan);
    // As if the process had died before it recorded who made the commits.
    rmSync(join(factoryHome(), "landed-commits.jsonl"), { force: true });
    for (let attempt = 1; attempt <= 2; attempt++) await finish(plan);

    const landed = headOf(plan, plan.target);
    const [, goalCommit, landedTip] = factoryGit(repo, "show", "-s", "--format=%P", landed).split(" ");
    expect(landedTip).toBe(tip);
    expect(titlesSince(plan, beforeLanding)).toEqual([PLAN_COMMIT.commit_title, "feat: w1"]);
    expect(intent).toMatchObject({ commit: landed, goalCommits: [{ commit: goalCommit, waves: [wave] }] });
    // Only a commit recorded once is found.
    expect(await readLandedCommit(repo, goalCommit)).toMatchObject({ kind: "goal", waves: [wave], goals: ["specification-1"] });
    expect(await readLandedCommit(repo, landed)).toMatchObject({ kind: "plan", waves: [wave], goals: ["specification-1"] });
    expect(git(upstream, "rev-parse", plan.target)).toBe(landed);
    await until(() => existsSync(hookRuns));
    expect(readFileSync(hookRuns, "utf8")).toBe(`${landed}\n`);
    expect((await readPlanState(plan.plan))!.landed?.commit).toBe(landed);
    expect(existsSync(join(runDir(plan.plan), "report.md"))).toBe(true);
    expect(readFileSync(ownerNotesPath(plan.plan), "utf8").match(/NOTE-w1/g)).toHaveLength(1);
    const cards = (await readWave(wave)).events.filter((event) => event.kind === "note" && event.by === "plan");
    expect(cards).toHaveLength(1);
  }, 60_000);

  test("a landing whose commits cannot be recorded still lands, its note saying so", async () => {
    const repo = await registeredRepo();
    const { plan } = await approvedPlanStore(repo);
    const { id: wave } = await mergedWave(plan, "w1", { goal: "specification-1" });
    mkdirSync(join(factoryHome(), "landed-commits.jsonl"), { recursive: true });

    const { commit: landed } = await finish(plan);

    expect(headOf(plan, plan.target)).toBe(landed);
    const notes = (await readWave(wave)).events.filter((event) => event.kind === "note" && event.by === "plan");
    expect(notes).toEqual([expect.objectContaining({ text: expect.stringContaining("recording who made its commits failed") })]);
  });

  test("a wave declared while a landing runs leaves the plan not landed, and the next landing covers it", async () => {
    const repo = await registeredRepo();
    const [started, release] = [join(caseDir, "started"), join(caseDir, "release")];
    const holdLanding = `touch ${started}; while [ ! -e ${release} ]; do sleep 0.05; done`;
    commit(repo, "factory.yaml", Bun.YAML.stringify({ gates: [], hooks: { after_merge: [["bash", "-c", holdLanding]] } }));
    const { plan } = await approvedPlanStore(repo);
    commit(plan.worktree, "bun.lock", "{}\n");
    await endedWave(plan, "w1", "merged");

    const landing = finish(plan);
    await until(() => existsSync(started));
    const lateWave = await endedWave(plan, "w2", "merged");
    writeFileSync(release, "");
    await landing;
    expect((await readPlanState(plan.plan))!.landed).not.toBeNull();
    expect(await isPlanLanded(plan.plan)).toBe(false);

    commit(plan.worktree, "late.txt", "late\n");
    await appendWaveEvent(lateWave, { kind: "changelog", text: "- ENTRY-late" });
    await finish(plan);
    expect(await isPlanLanded(plan.plan)).toBe(true);
    expect((await callAction("repos.changelog", { repo })).markdown).toContain("ENTRY-late");
  }, 60_000);

  test("past PLAN_FIX_WAVES a conflict with a new target commit still gets its fix wave", async () => {
    const plan = await conflictingPlan();
    for (let n = 1; n <= PLAN_FIX_WAVES; n++) await endedWave(plan, `fix-${n}`, "cancelled");
    expect((await finish(plan)).fixWave?.tag).toBe(`${planNameOf(plan.plan)}/fix-${PLAN_FIX_WAVES + 1}`);
  });

  /** A plan without a fix slot left whose merge gate is `gate`, its merged wave and its central tip. */
  async function planPastFixWaves(gate: string) {
    const repo = await registeredRepo();
    commit(repo, "factory.yaml", `merge_gates:\n  - ["${gate}"]\n`);
    const { plan } = await approvedPlanStore(repo);
    const tip = commit(plan.worktree, "planned.txt", "planned\n");
    const mergedWave = await endedWave(plan, "w1", "merged");
    for (let n = 1; n <= PLAN_FIX_WAVES; n++) await endedWave(plan, `fix-${n}`, "cancelled");
    return { plan, tip, mergedWave };
  }

  test("past PLAN_FIX_WAVES a red proof fails the landing once, without a second proof", async () => {
    const { plan, tip, mergedWave } = await planPastFixWaves("false");
    expect(await finish(plan)).toHaveProperty("proof");
    await until(async () => (await readPlanState(plan.plan))!.landingFailure !== null, 60_000);
    await runners.ended();
    expect((await readPlanState(plan.plan))!.stage).toBe("landing_failed");
    expect(await proofsOfCommit(plan.repo, tip)).toHaveLength(1);
    expect(await fixWavesOf(plan)).toEqual([]);
    expect((await readWave(mergedWave)).events.filter((event) => event.kind === "note")).toHaveLength(1);
  });

  test("past PLAN_FIX_WAVES a tip recorded red fails with that failure and starts no proof; one its environment failed is proven again", async () => {
    const { plan, tip } = await planPastFixWaves("true");
    await recordProof(plan.repo, tip, "gate");
    await expect(finish(plan)).rejects.toMatchObject({ code: "failed", message: expect.stringMatching(/recorded-gate.*gates\.prove/) });
    expect(await proofsOfCommit(plan.repo, tip)).toHaveLength(1);

    await recordProof(plan.repo, tip, "environment");
    await expect(finish(plan)).rejects.toMatchObject({ code: "failed" });
    expect(await proofsOfCommit(plan.repo, tip)).toHaveLength(3);
    await runners.ended();
  });
});
