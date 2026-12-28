/**
 * The wave runner's plan stage (`plan-stage.ts`), run by `runWave` over real git repos, its agents played by
 * `in-process-agents-test-kit.ts`.
 */
import { afterEach, beforeEach, describe, expect, spyOn, type Mock } from "bun:test";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { loadDefaults } from "../base/settings.ts";
import { basename, join } from "node:path";
import { openBrainstorm } from "./brainstorm.ts";
import { callAction } from "../core.ts";
import { git, until } from "../base/base-test-kit.ts";
import { isPlanLanded } from "./plan-store.ts";
import { startApprovedPlan } from "./plan-approval.ts";
import { appendPlanEvent, readPlanState, writeLandingIntent } from "./plan-state.ts";
import { appendPoints, planPoints, type Point } from "./plan-points.ts";
import { landFinishedPlan } from "./plan-stage.ts";
import { landPlanStore } from "../views/plan-card.ts";
import * as waveStore from "../wave/wave-store.ts";
import { appendWaveEvent, createWave, listWaves, readWave } from "../wave/wave-store.ts";
import { runWave } from "../wave/wave-runner.ts";
import { caseDir, commit, eachWave, getWave, useWaveFixture, WAVE } from "../wave/wave-test-kit.ts";
import { memoryStoreRoot } from "../base/store.ts";
import { useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";

useInProcessAgents();
useInProcessRunners();
const test = useWaveFixture();

describe("the wave runner", () => {
  /** A wave of a declared plan whose one task rests in `state` with nothing merged, so it ends without a review; answers the path of the plan's report. */
  async function planWave(state: string): Promise<string> {
    const store = `report-${crypto.randomUUID()}`;
    // The store exists before the wave is declared, so the wave's home lies in it.
    mkdirSync(join(memoryStoreRoot(), store), { recursive: true });
    const repo = await eachWave(["a"], state, store);
    await appendPlanEvent(store, { kind: "declared", repo, planName: store, branch: "plan", worktree: repo, target: "main", brainstormRepo: repo, origin: null });
    return join(memoryStoreRoot(), store, "run", "report.md");
  }

  test("a runner that merges a plan's wave leaves the plan's report holding the wave as merged", async () => {
    const reportPath = await planWave("done");
    await runWave(WAVE());
    const wave = await getWave();
    expect(wave.stage).toBe("merged");
    expect(readFileSync(reportPath, "utf8")).toContain(`${wave.tag} (${wave.id.slice(0, 8)}): merged`);
  }, 30_000);

  test("a runner step that does not merge writes no report", async () => {
    const reportPath = await planWave("cancelled");
    await runWave(WAVE());
    expect(existsSync(reportPath)).toBe(false);
  });
});

describe("landFinishedPlan and the plan's medium findings", () => {
  // The approval declares its waves without their runners: each would start an orchestrator no test here looks at.
  let pokes: Mock<typeof waveStore.pokeWaveRunner>;
  beforeEach(() => {
    pokes = spyOn(waveStore, "pokeWaveRunner").mockResolvedValue();
  });
  // Not `mock.restore()`: it would also take the runner kit's stand-ins away while their runners still work.
  afterEach(() => pokes.mockRestore());

  const minor = (waveId: string, text: string): Point => ({ id: text, kind: "minor", state: "open", text, file: "a.ts", line: 1, waveId, wave: "p/specification-1", task: "a", why: null });

  /** An approved plan `p` whose first wave merged, after `beforeMerge`, and left two open minor points. */
  async function endedPlan(name: string, beforeMerge?: (repo: string) => Promise<void>): Promise<{ repo: string; store: string; waveId: string }> {
    process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
    const repo = join(caseDir, name);
    mkdirSync(repo);
    git(repo, "init", "--quiet", "-b", "main");
    mkdirSync(join(caseDir, "agent", "factory"), { recursive: true });
    writeFileSync(join(caseDir, "agent", "factory", "models.yaml"), Bun.YAML.stringify(Object.values(loadDefaults().models)));
    commit(repo, "factory.yaml", "gates: []\n", "init");
    await callAction("repos.add", {}, { cwd: repo });
    const brainstorm = await openBrainstorm(repo);
    await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: a", today: [], requirements: ["REQ a"], constraints: [] }, "user");
    await brainstorm.logs.plan.add({ plan_name: "p", approved: "yes" }, "user");
    await startApprovedPlan(repo, "p", {});
    const store = `${basename(repo)}/p`;
    const plan = (await readPlanState(store))!;
    commit(plan.worktree, "landed.txt", "landed\n", "feat: a");
    const [wave] = await listWaves({ repo });
    await beforeMerge?.(repo);
    await appendWaveEvent(wave.declaration.id, { kind: "stage", stage: "merged", reason: null });
    await appendPoints(store, [minor(wave.declaration.id, "m1"), minor(wave.declaration.id, "m2")]);
    return { repo, store, waveId: wave.declaration.id };
  }
  const land = async (waveId: string) => landFinishedPlan((await readWave(waveId)).fold, landPlanStore);

  test("a finished plan with open minor points lands once, declaring no minors wave and leaving its points open; a wave declared after the landing reopens it", async () => {
    const { repo, store, waveId } = await endedPlan("lands-once");
    await land(waveId);
    expect(await isPlanLanded(store)).toBe(true);
    const { landed, stage, minorsWaves } = (await readPlanState(store))!;
    expect([stage, landed?.target, minorsWaves]).toEqual(["landed", "main", []]);
    expect((await listWaves({ repo })).map((wave) => wave.declaration.id)).toEqual([waveId]);
    expect((await planPoints(store)).map((point) => [point.id, point.state])).toEqual([["m1", "open"], ["m2", "open"]]);

    await land(waveId);
    expect((await readPlanState(store))!.landed).toEqual(landed);

    const tasks = [{ key: "a", title: "feat: b", request: "b" }];
    const { wave } = (await callAction("waves.start", { repo, tag: "p/later", title: "feat: b", request: "b", plan: store, tasks })) as { wave: { id: string } };
    expect(await isPlanLanded(store)).toBe(false);

    await appendWaveEvent(wave.id, { kind: "stage", stage: "cancelled", reason: null });
    await land(wave.id);
    expect(await isPlanLanded(store)).toBe(true);
  });

  test("an interrupted landing of a store that counts as landed is finished", async () => {
    const { repo, store, waveId } = await endedPlan("interrupted");
    const plan = (await readPlanState(store))!;
    git(repo, "merge", "--quiet", "--ff-only", plan.branch);
    const commit = git(repo, "rev-parse", "main");
    const wavesReadAt = new Date().toISOString();
    await writeLandingIntent(store, { commit, wavesReadAt, newlyCovered: [waveId], renderError: null });
    await appendPlanEvent(store, { kind: "landed", target: "main", commit, wavesReadAt });
    expect(await isPlanLanded(store)).toBe(true);
    for (let run = 1; run <= 2; run++) await land(waveId);
    const cards = (await readWave(waveId)).events.filter((event) => event.kind === "note" && event.by === "plan");
    expect(cards).toHaveLength(1);
  });

  test("landing the last dependency declares the waiting plan's wave with no session involved", async () => {
    const { repo, waveId } = await endedPlan("starts-waiting");
    const { logs } = await openBrainstorm(repo);
    const [dependency] = await logs.specification.state();
    await logs.specification.add({ plan_name: "next", title: "feat: next", today: [], requirements: ["REQ next"], constraints: [], after: [dependency.id] }, "user");
    await logs.plan.add({ plan_name: "next", approved: "yes" }, "user");
    await land(waveId);
    const waves = await listWaves({ plan: `${basename(repo)}/next` });
    expect(waves.map((wave) => wave.declaration.origin)).toEqual([null]);
  });

  test("a finished plan linked to a wave of a plan that has not landed stays unlanded without a failure, and lands right after the other plan landed", async () => {
    const { repo, store: upstreamStore, waveId: upstreamWave } = await endedPlan("held-back");
    const { logs } = await openBrainstorm(repo);
    const [upstreamGoal] = await logs.specification.state();
    await logs.specification.add({ plan_name: "next", title: "feat: next", today: [], requirements: ["REQ next"], constraints: [] }, "user");
    await logs.plan.add({ plan_name: "next", approved: "yes" }, "user");
    await startApprovedPlan(repo, "next", {});
    const store = `${basename(repo)}/next`;
    commit((await readPlanState(store))!.worktree, "next.txt", "next\n", "feat: next");
    const [{ declaration }] = await listWaves({ plan: store });
    const goal = (await logs.specification.state()).find((specification) => specification.plan_name === "next")!;
    await logs.specification.edit(goal.id, { after: [upstreamGoal.id] }, "user", goal.seq);
    await appendWaveEvent(declaration.id, { kind: "stage", stage: "merged", reason: null });

    await land(declaration.id);
    expect(await readPlanState(store)).toMatchObject({ landed: null, landingFailure: null });
    expect((await readWave(declaration.id)).events.filter((event) => event.kind === "note")).toEqual([]);

    // From here on the wake of the waiting plan runs its wave's runner.
    pokes.mockRestore();
    await land(upstreamWave);
    expect(await isPlanLanded(upstreamStore)).toBe(true);
    await until(() => isPlanLanded(store));
  }, 30_000);

  test("a failed landing is recorded and tried again only after a wave of the plan ends", async () => {
    const { store, waveId } = await endedPlan("fails");
    const dirt = join((await readPlanState(store))!.worktree, "dirt.txt");
    writeFileSync(dirt, "uncommitted\n");
    await land(waveId);
    expect((await readPlanState(store))!.stage).toBe("landing_failed");

    rmSync(dirt);
    await land(waveId);
    expect((await readPlanState(store))!.stage).toBe("landing_failed");

    await appendWaveEvent(waveId, { kind: "stage", stage: "merged", reason: null });
    await land(waveId);
    expect((await readPlanState(store))!.stage).toBe("landed");
  });

  test("a final wave runs the approval, so a specification added since gets its wave", async () => {
    const { repo, waveId } = await endedPlan("approves");
    const brainstorm = await openBrainstorm(repo);
    await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: b", today: [], requirements: ["REQ b"], constraints: [] }, "user");
    await land(waveId);
    expect(await listWaves({ repo })).toHaveLength(2);
  });

  test("a store with a specification still without a wave lands once every specification of its repository has a merged wave, its failing approval noted as plan_failed", async () => {
    const { repo, store, waveId } = await endedPlan("unserved");
    const brainstorm = await openBrainstorm(repo);
    // The title is no conventional commit title: the approval is refused, declares no wave and the specification stays without one.
    const { id: unserved } = await brainstorm.logs.specification.add({ plan_name: "p", title: "not conventional", today: [], requirements: ["REQ b"], constraints: [] }, "user");
    await land(waveId);
    const open = (await readPlanState(store))!;
    expect([open.landed, open.landingFailure]).toEqual([null, null]);

    const servingId = crypto.randomUUID();
    const base = git(repo, "rev-parse", open.branch);
    const serving = { id: servingId, repo, tag: "p/b", plan: store, title: "feat: b", request: "b", branch: "p-b", target: open.branch, base, origin: null, createdAt: new Date().toISOString(), overrides: {}, specifications: [unserved] };
    await createWave(serving);
    await appendWaveEvent(servingId, { kind: "stage", stage: "merged", reason: null });
    await land(servingId);
    expect((await readPlanState(store))!.stage).toBe("landed");
    const { events } = await readWave(servingId);
    // The landing notes its own failed approval too: only the opening tells the plan stage's note from it.
    expect(events.filter((event) => event.kind === "note" && event.by === "plan_failed" && event.text.startsWith("the approval of plan p failed"))).toHaveLength(1);
  });

  test("a plan whose specification was moved onto another wave with waves.update lands once that wave merged", async () => {
    const { repo, store, waveId } = await endedPlan("moved", async (repo) => {
      const { logs } = await openBrainstorm(repo);
      const { id: moved } = await logs.specification.add({ plan_name: "p", title: "feat: b", today: [], requirements: ["REQ b"], constraints: [] }, "user");
      await startApprovedPlan(repo, "p", {});
      const [serving, own] = await listWaves({ repo });
      await appendWaveEvent(own.declaration.id, { kind: "stage", stage: "cancelled", reason: null });
      await callAction("waves.update", { id: serving.declaration.id, specifications: [...serving.fold.specifications!, moved] });
    });
    await land(waveId);
    expect((await readPlanState(store))!.stage).toBe("landed");
    expect(await listWaves({ repo })).toHaveLength(2);
  });

  /** Makes `repo` a git repository with a commit of `factory.yaml` and registers it. */
  async function registeredRepo(repo: string): Promise<void> {
    mkdirSync(repo);
    git(repo, "init", "--quiet", "-b", "main");
    commit(repo, "factory.yaml", "gates: []\n", "init");
    await callAction("repos.add", {}, { cwd: repo });
  }

  /**
   * A plan `p` of two stores: specification-1 in `app` (the brainstorm's repository) builds on specification-2 in `base`,
   * added after it. Approved; the wave of specification-2 merged and its plan stage ran, so specification-1 has its wave.
   */
  async function twoStorePlan(name: string) {
    process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
    mkdirSync(join(caseDir, "agent", "factory"), { recursive: true });
    writeFileSync(join(caseDir, "agent", "factory", "models.yaml"), Bun.YAML.stringify(Object.values(loadDefaults().models)));
    const [app, base] = [join(caseDir, `${name}-app`), join(caseDir, `${name}-base`)];
    for (const repo of [app, base]) await registeredRepo(repo);
    const brainstorm = await openBrainstorm(app);
    const dependent = await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: app", today: [], requirements: ["REQ app"], constraints: [] }, "user");
    const builtOn = await brainstorm.logs.specification.add({ plan_name: "p", title: "feat: base", today: [], requirements: ["REQ base"], constraints: [], repo: base }, "user");
    await brainstorm.logs.specification.edit(dependent.id, { after: [builtOn.id] }, "user", dependent.seq);
    await brainstorm.logs.plan.add({ plan_name: "p", approved: "yes" }, "user");
    await startApprovedPlan(app, "p", {});
    const [appStore, baseStore] = [`${basename(app)}/p`, `${basename(base)}/p`];
    const baseWave = await mergeSpecificationWave(base, baseStore);
    await land(baseWave);
    const [appWave] = await listWaves({ repo: app });
    return { appStore, baseStore, appWave: appWave.declaration.id };
  }

  /** Commits a change in the central worktree of the store's plan and marks the store's only wave merged; answers the wave's id. */
  async function mergeSpecificationWave(repo: string, store: string): Promise<string> {
    commit((await readPlanState(store))!.worktree, `${basename(repo)}.txt`, "merged\n", "feat: merged");
    const [wave] = await listWaves({ repo });
    await appendWaveEvent(wave.declaration.id, { kind: "stage", stage: "merged", reason: null });
    return wave.declaration.id;
  }

  test("a plan of two stores lands only once every specification of both has a merged wave, the built-on store first; its failed landing keeps the second from landing and is noted to the supervisor", async () => {
    const { appStore, baseStore, appWave } = await twoStorePlan("two-stores");
    for (const store of [appStore, baseStore]) expect((await readPlanState(store))!.landed).toBeNull();

    const dirt = join((await readPlanState(baseStore))!.worktree, "dirt.txt");
    writeFileSync(dirt, "uncommitted\n");
    await mergeSpecificationWave(join(caseDir, "two-stores-app"), appStore);
    await land(appWave);

    const failure = (await readPlanState(baseStore))!.landingFailure!;
    expect((await readPlanState(appStore))!.landed).toBeNull();
    const notes = (await readWave(appWave)).events.filter((event) => event.kind === "note" && event.by === "plan_failed");
    expect(notes).toHaveLength(1);
    expect(JSON.stringify(notes[0])).toContain(JSON.stringify(failure.reason).slice(1, -1));

    rmSync(dirt);
    await appendWaveEvent(appWave, { kind: "stage", stage: "merged", reason: null });
    await land(appWave);
    const [app, base] = [(await readPlanState(appStore))!.landed!, (await readPlanState(baseStore))!.landed!];
    expect(base.at < app.at).toBe(true);
  });
});
