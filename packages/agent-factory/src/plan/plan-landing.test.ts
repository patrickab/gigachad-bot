/**
 * A plan's landing by `plans.finish` (`plan-landing.ts`): what refuses it, what stops it, its fix waves, and how one whose
 * process was killed is finished, over real git repos.
 */
import { describe, expect, test } from "bun:test";
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { expectError, git, until } from "../base/base-test-kit.ts";
import { approvedPlanStore, caseDir, useCoreFixture } from "../task/core-test-kit.ts";
import { registeredRepo } from "../actions/actions-test-kit.ts";
import type { PlanState, WaveStage } from "../answers.ts";
import { callAction } from "../core.ts";
import { PLAN_FIX_WAVES } from "./plan-landing.ts";
import { taskMarkdown } from "../task/task-shape.ts";
import { planNameOf } from "../wave/wave-store.ts";
import { proofsDir, proofView } from "../central/central.ts";
import { ownerNotesPath } from "./owner-notes.ts";
import { readPlanState, runDir } from "./plan-state.ts";
import { isPlanLanded, isPlanLanding } from "./plan-store.ts";
import { appendWaveEvent, createWave, listWaves, readWave } from "../wave/wave-store.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";

const runners = useInProcessRunners();
useCoreFixture();

describe("plans.finish on a landing stop", () => {
  const commit = (cwd: string, file: string, text: string) => {
    writeFileSync(join(cwd, file), text);
    git(cwd, "add", file);
    git(cwd, "commit", "-qm", `feat: ${file}`);
    return git(cwd, "rev-parse", "HEAD");
  };
  /** A wave of `plan` tagged `<plan name>/<name>` that rests in `stage`. */
  const endedWave = async (plan: PlanState, name: string, stage: WaveStage) => {
    const id = crypto.randomUUID();
    const base = git(plan.repo, "rev-parse", plan.branch);
    const tag = `${planNameOf(plan.plan)}/${name}`;
    await createWave({ id, repo: plan.repo, tag, plan: plan.plan, title: "feat: w", request: "r", branch: `${plan.branch}-${name}`, target: plan.branch, base, origin: null, createdAt: new Date().toISOString(), overrides: {} });
    await appendWaveEvent(id, { kind: "stage", stage, reason: null });
    return id;
  };
  const finish = (plan: PlanState) => callAction("plans.finish", { plan: plan.plan }, { cwd: plan.repo }) as Promise<{ commit: string; proof?: string; checkoutCollides?: string[]; fixWave?: { id: string; tag: string } }>;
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

  test("a conflicting target declares the fix wave on the target merged into central with its markers", async () => {
    const plan = await conflictingPlan();
    const [centralBefore, targetTip] = [headOf(plan, plan.branch), headOf(plan, plan.target)];
    const answer = await finish(plan);
    await expectFixWave(plan, answer);
    const markers = headOf(plan, plan.branch);
    expect(answer.commit).toBe(markers);
    expect(git(plan.repo, "rev-list", "--parents", "-n", "1", markers)).toBe(`${markers} ${centralBefore} ${targetTip}`);
    expect(git(plan.repo, "show", `${markers}:a.txt`)).toContain("<<<<<<<");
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

  test("a target conflicting in factory.yaml too declares the fix wave on the target's factory.yaml whole, its request naming the plan's version", async () => {
    const plan = await conflictingPlan();
    const mergeBase = headOf(plan, `${plan.branch}^`);
    const centralBefore = commit(plan.worktree, "factory.yaml", configOf(2));
    commit(plan.repo, "factory.yaml", configOf(3));
    await expectFixWave(plan, await finish(plan));
    expect(git(plan.repo, "show", `${plan.branch}:factory.yaml`)).toBe(configOf(3).trim());
    expect(git(plan.repo, "show", `${plan.branch}:a.txt`)).toContain("<<<<<<<");
    const request = await fixRequestOf(plan);
    expect(request).toContain(`${centralBefore}:factory.yaml`);
    expect(request).toContain(`${mergeBase}:factory.yaml`);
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

  test("a tip whose proof failed declares the fix wave once the proof's runner pokes the plan, central unmoved", async () => {
    const repo = await registeredRepo();
    writeFileSync(join(repo, "factory.yaml"), 'merge_gates:\n  - ["false"]\n');
    git(repo, "commit", "-qam", "feat: red gate");
    const { plan } = await approvedPlanStore(repo);
    commit(plan.worktree, "planned.txt", "planned\n");
    const mergedWave = await endedWave(plan, "w1", "merged");
    const tip = headOf(plan, plan.branch);
    expect(await finish(plan)).toHaveProperty("proof");
    // The failing proof pokes the ended wave, whose runner calls plans.finish again.
    await until(async () => (await readPlanState(plan.plan))!.landingFailure !== null, 60_000);
    const [fixWave] = await fixWavesOf(plan);
    expect((await readPlanState(plan.plan))!.landingFailure?.reason).toContain(`${planNameOf(plan.plan)}/fix-1`);
    expect(fixWave.fold.tasks.map((task) => task.key)).toEqual(["fix"]);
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

  test("a landing's changelog names each merged wave once with its own commit, in the order they merged", async () => {
    const { plan } = await approvedPlanStore(await registeredRepo());
    const mergedWave = async (name: string, at: string) => {
      const id = await endedWave(plan, name, "merged");
      const to = commit(plan.worktree, `${name}.txt`, `${name}\n`);
      await appendWaveEvent(id, { kind: "changelog", text: `- ENTRY-${name}` });
      await appendWaveEvent(id, { kind: "merge", ok: true, from: headOf(plan, `${to}^`), to, at } as Parameters<typeof appendWaveEvent>[1]);
      return to;
    };
    const markdownOf = async () => (await callAction("repos.changelog", { repo: plan.repo })).markdown;
    // Declared first, merged last.
    const late = await mergedWave("w1", "2026-12-24T02:00:00.000Z");
    const early = await mergedWave("w2", "2026-12-24T01:00:00.000Z");
    await appendWaveEvent(await endedWave(plan, "w3", "cancelled"), { kind: "changelog", text: "- ENTRY-w3" });
    await finish(plan);

    const markdown = await markdownOf();
    expect(markdown).not.toContain("ENTRY-w3");
    const [newest, oldest] = markdown.split("\n## ").slice(1);
    expect(newest).toContain("ENTRY-w1");
    expect(newest).toContain(late.slice(0, 8));
    expect(oldest).toContain("ENTRY-w2");
    expect(oldest).toContain(early.slice(0, 8));

    await mergedWave("w4", "2026-12-24T03:00:00.000Z");
    await finish(plan);
    const entries = (await markdownOf()).match(/ENTRY-w\d/g);
    expect(entries).toEqual(["ENTRY-w4", "ENTRY-w1", "ENTRY-w2"]);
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
    git(plan.worktree, "merge", "-q", "--ff-only", plan.target);
    for (const name of ["w3", "w4"]) {
      await endedWave(plan, name, "cancelled");
      await finish(plan);
      expect((await readPlanState(plan.plan))!.landed?.commit).toBe(madeByHand);
      expect(await isPlanLanded(plan.plan)).toBe(true);
      expect(await isPlanLanding(plan.repo, madeByHand)).toBe(false);
    }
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
    writeFileSync(join(repo, "factory.yaml"), Bun.YAML.stringify({ gates: [], hooks: { after_merge: afterMerge, after_land: [["bash", "-c", `echo "$FACTORY_COMMIT" >> ${hookRuns}`]] } }));
    git(repo, "commit", "-qam", "feat: hooks");
    const { plan } = await approvedPlanStore(repo);
    const upstream = join(caseDir, "upstream.git");
    git(repo, "init", "--quiet", "--bare", upstream);
    git(repo, "remote", "add", "origin", upstream);
    git(repo, "push", "--quiet", "-u", "origin", plan.target);
    if (prePush !== null) writeFileSync(join(repo, ".git", "hooks", "pre-push"), prePush, { mode: 0o755 });
    // Only a change of a lockfile runs `hooks.after_merge`.
    const tip = commit(plan.worktree, "bun.lock", "{}\n");
    const wave = await endedWave(plan, "w1", "merged");
    const ownerNote = { audience: "owner", section: "can_do", text: "NOTE-w1" };
    await appendWaveEvent(wave, { kind: "orchestrated", deviations: [], decisions: [], owner_notes: [ownerNote] } as unknown as Parameters<typeof appendWaveEvent>[1]);

    const cli = join(import.meta.dir, "..", "cli.ts");
    const killed = Bun.spawnSync(["bun", cli, "plans.finish", JSON.stringify({ plan: plan.plan })], { cwd: repo, env: process.env });
    expect(killed.signalCode).toBe("SIGKILL");
    expect(git(upstream, "rev-parse", plan.target)).not.toBe(headOf(plan, plan.target));

    for (let attempt = 1; attempt <= 2; attempt++) await finish(plan);

    const landed = headOf(plan, plan.target);
    git(repo, "merge-base", "--is-ancestor", tip, landed);
    expect(git(upstream, "rev-parse", plan.target)).toBe(landed);
    await until(() => existsSync(hookRuns));
    expect(readFileSync(hookRuns, "utf8")).toBe(`${landed}\n`);
    expect((await readPlanState(plan.plan))!.landed?.commit).toBe(landed);
    expect(existsSync(join(runDir(plan.plan), "report.md"))).toBe(true);
    expect(readFileSync(ownerNotesPath(plan.plan), "utf8").match(/NOTE-w1/g)).toHaveLength(1);
    const cards = (await readWave(wave)).events.filter((event) => event.kind === "note" && event.by === "plan");
    expect(cards).toHaveLength(1);
  }, 60_000);

  test("a wave declared while a landing runs leaves the plan not landed, and the next landing covers it", async () => {
    const repo = await registeredRepo();
    const [started, release] = [join(caseDir, "started"), join(caseDir, "release")];
    const holdLanding = `touch ${started}; while [ ! -e ${release} ]; do sleep 0.05; done`;
    writeFileSync(join(repo, "factory.yaml"), Bun.YAML.stringify({ gates: [], hooks: { after_merge: [["bash", "-c", holdLanding]] } }));
    git(repo, "commit", "-qam", "feat: hooks");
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

  test("past PLAN_FIX_WAVES a stop fails the landing as before", async () => {
    const plan = await conflictingPlan();
    for (let n = 1; n <= PLAN_FIX_WAVES; n++) await endedWave(plan, `fix-${n}`, "cancelled");
    const centralBefore = headOf(plan, plan.branch);
    await expectError(finish(plan), "failed");
    expect(await fixWavesOf(plan)).toEqual([]);
    expect(headOf(plan, plan.branch)).toBe(centralBefore);
    expect((await readPlanState(plan.plan))!.stage).toBe("landing_failed");
  });
  test("past PLAN_FIX_WAVES a red proof fails the landing once: its failing re-proof starts no further landing", async () => {
    const repo = await registeredRepo();
    writeFileSync(join(repo, "factory.yaml"), 'merge_gates:\n  - ["false"]\n');
    git(repo, "commit", "-qam", "feat: red gate");
    const { plan } = await approvedPlanStore(repo);
    commit(plan.worktree, "planned.txt", "planned\n");
    const mergedWave = await endedWave(plan, "w1", "merged");
    for (let n = 1; n <= PLAN_FIX_WAVES; n++) await endedWave(plan, `fix-${n}`, "cancelled");
    expect(await finish(plan)).toHaveProperty("proof");
    const proofs = async () => Promise.all(readdirSync(proofsDir()).filter((name) => name.endsWith(".jsonl")).map((name) => proofView(name.slice(0, -".jsonl".length))));
    // The first proof's poke lands once (fails, a re-proof starts); the re-proof's poke finds the end handled.
    await until(async () => (await proofs()).length === 2 && (await proofs()).every((proof) => proof.state === "failing"), 60_000);
    await runners.ended();
    expect((await readPlanState(plan.plan))!.stage).toBe("landing_failed");
    expect(await fixWavesOf(plan)).toEqual([]);
    expect((await readWave(mergedWave)).events.filter((event) => event.kind === "note")).toHaveLength(1);
  });
});
