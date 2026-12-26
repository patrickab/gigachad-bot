/**
 * The standing of a plan (`plan-standing.ts`) for every plan state of contract work-graph, over plan stores and waves
 * written by hand in the wave fixture's home (`wave-test-kit.ts`): nothing starts.
 */
import { expect } from "bun:test";
import { mkdirSync, rmSync } from "node:fs";
import { basename, join } from "node:path";
import type { WaveStage, WorkLink, WorkState } from "../answers.ts";
import { lockFile } from "../base/lock.ts";
import { git } from "../base/base-test-kit.ts";
import { appendWaveEvent, createWave } from "../wave/wave-store.ts";
import { caseDir, commit, declaration, useWaveFixture } from "../wave/wave-test-kit.ts";
import { appendArchitectEvent, architectJob, MAX_CUT_OFF_TURNS } from "./architect.ts";
import { lookBrainstorm, openBrainstorm, type Brainstorm } from "./brainstorm.ts";
import { planStandings, planStoreWaves } from "./plan-standing.ts";
import { appendPlanEvent } from "./plan-state.ts";

const test = useWaveFixture();

/** After every landing a test records, so a wave declared then reopens its plan. */
const AFTER_LANDING = "2999-01-01T00:00:00.000Z";

/** One brainstorm whose plans and their stores a case writes; a plan is named by its record id. */
class World {
  private constructor(
    readonly brainstorm: Brainstorm,
    readonly repo: string,
  ) {}

  static async create(): Promise<World> {
    process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
    const repo = join(caseDir, "repo");
    mkdirSync(repo);
    git(repo, "init", "--quiet", "-b", "main");
    commit(repo, "factory.yaml", "gates: []\n", "init");
    return new World(await openBrainstorm(repo), repo);
  }

  /** A plan record with one specification; `approved` unless said otherwise. */
  async plan(planName: string, record: { approved?: "yes" | "no"; parked?: "yes"; after?: string[] } = {}): Promise<string> {
    await this.specification(planName);
    return (await this.brainstorm.logs.plan.add({ plan_name: planName, approved: "yes", ...record }, "user")).id;
  }

  async specification(planName: string, repo = ""): Promise<string> {
    return (await this.brainstorm.logs.specification.add({ plan_name: planName, title: `feat: ${planName}`, repo }, "user")).id;
  }

  /** Adds a store in the new repository `other` to the started plan `id`, without a wave or a specification. */
  async otherStore(id: string): Promise<{ repo: string; store: string }> {
    const repo = join(caseDir, "other");
    mkdirSync(repo);
    git(repo, "init", "--quiet", "-b", "main");
    const { plan } = this.brainstorm.logs;
    const record = (await plan.get(id))!;
    const planName = String(record.plan_name);
    const store = `other/${planName}`;
    await appendPlanEvent(store, { kind: "declared", repo, planName, branch: planName, worktree: repo, target: "main", brainstormRepo: this.repo, origin: null });
    await plan.edit(id, { factory_plans: [...(record.factory_plans as string[]), store] }, "factory", record.seq);
    return { repo, store };
  }

  /** A started plan with an unmerged specification, that asks for the architect its `other` store still needs. */
  async unmergedPlanBesideArchitect(planName: string): Promise<{ id: string; store: string; otherStore: string }> {
    const { id, store } = await this.startedPlan(planName);
    await this.wave(store, "merged", { specifications: [] });
    await this.wave(store, "cancelled");
    await appendArchitectEvent(store, { kind: "turn", id: "turn-1", origin: null });
    await appendArchitectEvent(store, { kind: "end", id: "turn-1", state: "done", decisions: [], specifications: [] });
    const { repo, store: otherStore } = await this.otherStore(id);
    await this.specification(planName, repo);
    const { plan } = this.brainstorm.logs;
    await plan.edit(id, { architect: "yes" }, "user", (await plan.get(id))!.seq);
    return { id, store, otherStore };
  }

  /** An approved plan that has started, with its store. */
  async startedPlan(planName: string): Promise<{ id: string; store: string }> {
    const id = await this.plan(planName);
    const store = `${basename(this.repo)}/${planName}`;
    await appendPlanEvent(store, { kind: "declared", repo: this.repo, planName, branch: planName, worktree: this.repo, target: "main", brainstormRepo: this.repo, origin: null });
    const { plan } = this.brainstorm.logs;
    await plan.edit(id, { factory_plans: [store] }, "factory", (await plan.get(id))!.seq);
    return { id, store };
  }

  /** A wave of `store` in `stage`, serving every specification of its plan unless `specifications` says otherwise. */
  async wave(store: string, stage: WaveStage, overrides: { tag?: string; createdAt?: string; specifications?: string[] } = {}): Promise<string> {
    const planName = basename(store);
    const items = await this.brainstorm.logs.specification.query((item) => item.plan_name === planName);
    const id = crypto.randomUUID();
    await createWave(declaration(id, { repo: this.repo, plan: store, tag: `${planName}/w`, specifications: items.map((item) => item.id), ...overrides }));
    await appendWaveEvent(id, { kind: "stage", stage, reason: null });
    return id;
  }

  /** A started plan whose only wave of its own was cancelled, with a fix wave in `stage` for a conflict with its target. */
  async cancelledPlanWithConflictFix(planName: string, stage: WaveStage): Promise<{ id: string; store: string }> {
    const started = await this.cancelledPlan(planName);
    const fixWave = await this.wave(started.store, stage, { specifications: [] });
    await appendWaveEvent(fixWave, { kind: "conflict", phase: "sync", key: "fix", head: "abc", onto: "def", files: ["a.txt"], from: { kind: "target" } });
    await appendWaveEvent(fixWave, { kind: "tasks", tasks: [{ key: "fix", title: "fix: a", request: "r", after: [], id: crypto.randomUUID() }] });
    return started;
  }

  async landedPlan(planName: string): Promise<{ id: string; store: string }> {
    const started = await this.startedPlan(planName);
    await this.wave(started.store, "merged");
    await appendPlanEvent(started.store, { kind: "landed", target: "main", commit: "abc" });
    return started;
  }

  async failedPlan(planName: string): Promise<{ id: string; store: string }> {
    const started = await this.startedPlan(planName);
    await this.wave(started.store, "merged");
    await appendPlanEvent(started.store, { kind: "landing_failed", reason: "the gate is red" });
    return started;
  }

  /** A started plan without waves whose architect was cut off in `count` turns in a row. */
  async cutOffArchitectPlan(planName: string, count: number): Promise<{ id: string; store: string }> {
    const started = await this.startedPlan(planName);
    for (let turn = 1; turn <= count; turn++) await appendArchitectEvent(started.store, { kind: "turn", id: `turn-${turn}`, origin: null });
    return started;
  }

  /** A started plan without waves whose architect turn failed. */
  async failedArchitectPlan(planName: string): Promise<{ id: string; store: string }> {
    const started = await this.startedPlan(planName);
    await appendArchitectEvent(started.store, { kind: "turn", id: "turn-1", origin: null });
    await appendArchitectEvent(started.store, { kind: "end", id: "turn-1", state: "failed", error: "no agent slot" });
    return started;
  }

  async cancelledPlan(planName: string): Promise<{ id: string; store: string }> {
    const started = await this.startedPlan(planName);
    await this.wave(started.store, "cancelled");
    return started;
  }

  async standingOf(id: string) {
    const look = await lookBrainstorm(this.brainstorm);
    const standings = await planStandings(this.brainstorm, look, await planStoreWaves(look));
    expect([...standings.keys()]).toEqual(look.logs.plan.items.map((item) => item.id));
    return standings.get(id)!;
  }
}

type Case = {
  name: string;
  /** Writes the case and answers the id of the plan to judge. */
  arrange(world: World): Promise<string>;
  state: WorkState;
  /** Parts of the sentence; absent: `why` is null. */
  why?: string[];
  after?: WorkLink[];
  isStarted?: boolean;
};

const link = (id: string, fulfilled: boolean, reason: string | null = null): WorkLink => ({ id, reason, fulfilled });

const CASES: Case[] = [
  { name: "not approved", state: "draft", arrange: (world) => world.plan("p", { approved: "no" }) },
  { name: "set aside", state: "parked", arrange: (world) => world.plan("p", { approved: "no", parked: "yes" }) },
  { name: "approved without links", state: "ready", arrange: (world) => world.plan("p") },
  {
    name: "approved, its start refused by an open question",
    state: "stuck",
    why: ["open questions", "question-1"],
    async arrange(world) {
      const { idea, question, specification } = world.brainstorm.logs;
      await idea.add({ title: "i" }, "user");
      await question.add({ title: "q", from: ["idea-1"] }, "user");
      const id = await world.plan("p");
      const [item] = await specification.state();
      await specification.edit(item!.id, { from: ["idea-1"] }, "user", item!.seq);
      return id;
    },
  },
  {
    name: "approved, its start refused by a branch of its name",
    state: "stuck",
    why: ["has a branch p already"],
    async arrange(world) {
      git(world.repo, "branch", "p");
      return world.plan("p");
    },
  },
  {
    name: "approved, its start refused without a committed factory.yaml on the checked-out branch",
    state: "stuck",
    why: ["branch main has no factory.yaml"],
    async arrange(world) {
      git(world.repo, "rm", "--quiet", "--cached", "factory.yaml");
      git(world.repo, "commit", "--quiet", "-m", "untrack the config");
      return world.plan("p");
    },
  },
  { name: "started without a wave", state: "running", isStarted: true, arrange: async (world) => (await world.startedPlan("p")).id },
  {
    name: "started with an open wave",
    state: "running",
    isStarted: true,
    async arrange(world) {
      const { id, store } = await world.startedPlan("p");
      await world.wave(store, "building");
      return id;
    },
  },
  {
    name: "every wave merged, not landed yet",
    state: "running",
    isStarted: true,
    async arrange(world) {
      const { id, store } = await world.startedPlan("p");
      await world.wave(store, "merged");
      return id;
    },
  },
  {
    name: "every wave final, a specification without a merged wave",
    state: "stuck",
    why: ["specification-1"],
    isStarted: true,
    async arrange(world) {
      const { id, store } = await world.startedPlan("p");
      await world.wave(store, "merged", { specifications: [] });
      await world.wave(store, "cancelled");
      return id;
    },
  },
  {
    name: "every wave merged, a specification without a wave",
    state: "running",
    isStarted: true,
    async arrange(world) {
      const { id, store } = await world.startedPlan("p");
      await world.wave(store, "merged");
      await world.specification("p");
      return id;
    },
  },
  {
    name: "a specification whose only wave was cancelled beside a merged one",
    state: "stuck",
    why: ["specification-2"],
    isStarted: true,
    async arrange(world) {
      const { id, store } = await world.startedPlan("p");
      await world.wave(store, "merged");
      await world.wave(store, "cancelled", { specifications: [await world.specification("p")] });
      return id;
    },
  },
  {
    name: "a store without waves after a failed architect turn",
    state: "stuck",
    why: ["no agent slot"],
    isStarted: true,
    arrange: async (world) => (await world.failedArchitectPlan("p")).id,
  },
  {
    name: "a store without waves whose architect runs again after a failed turn",
    state: "running",
    isStarted: true,
    async arrange(world) {
      const { id, store } = await world.failedArchitectPlan("p");
      await appendArchitectEvent(store, { kind: "turn", id: "turn-2", origin: null });
      return id;
    },
  },
  {
    name: "a store without waves whose architect was cut off, but may be started again",
    state: "running",
    isStarted: true,
    arrange: async (world) => (await world.cutOffArchitectPlan("p", MAX_CUT_OFF_TURNS - 1)).id,
  },
  {
    name: "a store without waves whose architect was cut off as often as allowed",
    state: "stuck",
    why: ["its architect was cut off"],
    isStarted: true,
    arrange: async (world) => (await world.cutOffArchitectPlan("p", MAX_CUT_OFF_TURNS)).id,
  },
  {
    name: "a store without waves in the last turn its architect is allowed",
    state: "running",
    isStarted: true,
    async arrange(world) {
      const { id, store } = await world.cutOffArchitectPlan("p", MAX_CUT_OFF_TURNS);
      await lockFile(architectJob.files(store).lock, "the architect is busy"); // this process stands in for the runner
      return id;
    },
  },
  {
    name: "an unmerged specification while another store's architect waits for its first turn",
    state: "running",
    isStarted: true,
    arrange: async (world) => (await world.unmergedPlanBesideArchitect("p")).id,
  },
  {
    name: "an unmerged specification while another store's architect runs",
    state: "running",
    isStarted: true,
    async arrange(world) {
      const { id, otherStore } = await world.unmergedPlanBesideArchitect("p");
      await appendArchitectEvent(otherStore, { kind: "turn", id: "turn-1", origin: null });
      await lockFile(architectJob.files(otherStore).lock, "the architect is busy"); // this process stands in for the runner
      return id;
    },
  },
  {
    name: "an unmerged specification after another store's architect failed",
    state: "stuck",
    why: ["specification-1"],
    isStarted: true,
    async arrange(world) {
      const { id, otherStore } = await world.unmergedPlanBesideArchitect("p");
      await appendArchitectEvent(otherStore, { kind: "turn", id: "turn-1", origin: null });
      await appendArchitectEvent(otherStore, { kind: "end", id: "turn-1", state: "failed", error: "no agent slot" });
      return id;
    },
  },
  {
    name: "an unmerged specification after the runner of another store's architect died",
    state: "stuck",
    why: ["specification-1"],
    isStarted: true,
    async arrange(world) {
      const { id, otherStore } = await world.unmergedPlanBesideArchitect("p");
      await appendArchitectEvent(otherStore, { kind: "turn", id: "turn-1", origin: null });
      return id;
    },
  },
  {
    name: "landed beside a store without waves and specifications",
    state: "done",
    isStarted: true,
    async arrange(world) {
      const { id } = await world.landedPlan("p");
      await world.otherStore(id);
      return id;
    },
  },
  {
    name: "landed beside a store without waves and specifications whose repository is gone",
    state: "done",
    isStarted: true,
    async arrange(world) {
      const { id } = await world.landedPlan("p");
      rmSync((await world.otherStore(id)).repo, { recursive: true });
      return id;
    },
  },
  {
    name: "its only store has neither waves nor specifications",
    state: "running",
    isStarted: true,
    async arrange(world) {
      const { id } = await world.startedPlan("p");
      await world.brainstorm.logs.specification.purge("specification-1", "user");
      return id;
    },
  },
  {
    name: "a specification still to land in a repository that is gone",
    state: "stuck",
    why: ["/other"],
    isStarted: true,
    async arrange(world) {
      const { id } = await world.landedPlan("p");
      const { repo } = await world.otherStore(id);
      await world.specification("p", repo);
      rmSync(repo, { recursive: true });
      return id;
    },
  },
  { name: "landed", state: "done", isStarted: true, arrange: async (world) => (await world.landedPlan("p")).id },
  {
    name: "reopened after its landing",
    state: "running",
    isStarted: true,
    async arrange(world) {
      const { id, store } = await world.landedPlan("p");
      await world.wave(store, "building", { createdAt: AFTER_LANDING });
      return id;
    },
  },
  { name: "every wave cancelled", state: "cancelled", isStarted: true, arrange: async (world) => (await world.cancelledPlan("p")).id },
  {
    name: "every wave cancelled beside a merged conflict fix wave",
    state: "cancelled",
    isStarted: true,
    arrange: async (world) => (await world.cancelledPlanWithConflictFix("p", "merged")).id,
  },
  {
    name: "every wave cancelled beside an open conflict fix wave",
    state: "running",
    isStarted: true,
    arrange: async (world) => (await world.cancelledPlanWithConflictFix("p", "building")).id,
  },
  { name: "its landing failed without a fix wave", state: "stuck", why: ["the gate is red"], isStarted: true, arrange: async (world) => (await world.failedPlan("p")).id },
  {
    name: "its landing failed with an open fix wave",
    state: "running",
    isStarted: true,
    async arrange(world) {
      const { id, store } = await world.failedPlan("p");
      await world.wave(store, "building", { tag: "p/fix-1", specifications: [] });
      return id;
    },
  },
  {
    name: "its landing failed and its fix wave merged since, so it lands again",
    state: "running",
    isStarted: true,
    async arrange(world) {
      const { id, store } = await world.failedPlan("p");
      await Bun.sleep(2); // the fix wave ends in a later millisecond than the failure
      await world.wave(store, "merged", { tag: "p/fix-1", specifications: [] });
      return id;
    },
  },
  {
    name: "behind a landed plan",
    state: "ready",
    after: [link("plan-1", true, "its store")],
    async arrange(world) {
      await world.landedPlan("dependency");
      return world.plan("p", { after: ["plan-1: its store"] });
    },
  },
  {
    name: "behind a landed plan with a store without waves and specifications",
    state: "ready",
    after: [link("plan-1", true)],
    async arrange(world) {
      const { id } = await world.landedPlan("dependency");
      await world.otherStore(id);
      return world.plan("p", { after: ["plan-1"] });
    },
  },
  {
    name: "behind a plan reopened after its landing",
    state: "ready",
    after: [link("plan-1", true)],
    async arrange(world) {
      const { store } = await world.landedPlan("dependency");
      await world.wave(store, "building", { createdAt: AFTER_LANDING });
      return world.plan("p", { after: ["plan-1"] });
    },
  },
  {
    name: "behind a running plan and a landed one",
    state: "waiting",
    why: ["plan-2 (running)"],
    after: [link("plan-2", false), link("plan-1", true)],
    async arrange(world) {
      await world.landedPlan("landed");
      await world.startedPlan("running");
      return world.plan("p", { after: ["plan-2", "plan-1"] });
    },
  },
  {
    name: "behind a draft",
    state: "waiting",
    why: ["plan-1", "needs approval"],
    after: [link("plan-1", false)],
    async arrange(world) {
      await world.plan("dependency", { approved: "no" });
      return world.plan("p", { after: ["plan-1"] });
    },
  },
  {
    name: "behind a parked plan",
    state: "waiting",
    why: ["plan-1", "is parked"],
    after: [link("plan-1", false)],
    async arrange(world) {
      await world.plan("dependency", { approved: "no", parked: "yes" });
      return world.plan("p", { after: ["plan-1"] });
    },
  },
  {
    name: "behind a cancelled plan",
    state: "stuck",
    why: ["plan-1", "cancelled"],
    after: [link("plan-1", false)],
    async arrange(world) {
      await world.cancelledPlan("dependency");
      return world.plan("p", { after: ["plan-1"] });
    },
  },
  {
    name: "a chain behind a stuck plan",
    state: "stuck",
    why: ["plan-2", "stuck"],
    after: [link("plan-2", false)],
    async arrange(world) {
      await world.failedPlan("dependency");
      await world.plan("between", { after: ["plan-1"] });
      return world.plan("p", { after: ["plan-2"] });
    },
  },
  {
    name: "a link to a deleted plan beside one to a running plan",
    state: "stuck",
    why: ["plan-1"],
    after: [link("plan-2", false)],
    async arrange(world) {
      await world.plan("deleted");
      await world.startedPlan("running");
      const id = await world.plan("p", { after: ["plan-1", "plan-2"] });
      await world.brainstorm.logs.plan.purge("plan-1", "user");
      return id;
    },
  },
];

for (const { name, arrange, state, why, after = [], isStarted = false } of CASES) {
  test(`a plan is ${state}: ${name}`, async () => {
    const world = await World.create();
    const standing = await world.standingOf(await arrange(world));
    expect(standing).toMatchObject({ state, after, isStarted });
    if (why === undefined) expect(standing.why).toBeNull();
    for (const part of why ?? []) expect(standing.why).toContain(part);
  });
}
