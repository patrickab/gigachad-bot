/**
 * The standing of a plan (`plan-standing.ts`) for every plan state of contract work-graph with its cause (contract
 * work-graph-answer), and the waves of the plan
 * stores it is judged by, over plan stores and waves written by hand in the wave fixture's home (`wave-test-kit.ts`):
 * nothing starts.
 */
import { expect } from "bun:test";
import { readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import type { WaveStage, WorkCause, WorkLink, WorkState } from "../answers.ts";
import { lockFile } from "../base/lock.ts";
import { git } from "../base/base-test-kit.ts";
import { appendWaveEvent, appendWaveEvents, createWave, listWaves, removeWave, UnreadableWave, wavesDir } from "../wave/wave-store.ts";
import { declaration, makeUnreadable, standStill, useWaveFixture } from "../wave/wave-test-kit.ts";
import { lookWave } from "../wave/wave-views.ts";
import { appendArchitectEvent, architectJob, MAX_CUT_OFF_TURNS } from "./architect.ts";
import { lookBrainstorm, openBrainstorm, type Brainstorm } from "./brainstorm.ts";
import { planStandings, planStoreWaves } from "./plan-standing.ts";
import { appendPlanEvent } from "./plan-state.ts";
import { repoOnMain, startPlanByHand } from "./plan-test-kit.ts";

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
    const repo = repoOnMain();
    return new World(await openBrainstorm(repo), repo);
  }

  /** A plan record with one specification; `approved` unless said otherwise. */
  async plan(planName: string, record: { approved?: "yes" | "no"; parked?: "yes" } = {}): Promise<string> {
    await this.specification(planName);
    return (await this.brainstorm.logs.plan.add({ plan_name: planName, approved: "yes", ...record }, "user")).id;
  }

  async specification(planName: string, repo = "", after: string[] = []): Promise<string> {
    return (await this.brainstorm.logs.specification.add({ plan_name: planName, title: `feat: ${planName}`, repo, after }, "user")).id;
  }

  /** Links the first specification of the plan to the goals `after` names. */
  async link(planName: string, ...after: string[]): Promise<void> {
    const { specification } = this.brainstorm.logs;
    const [goal] = await specification.query((item) => item.plan_name === planName);
    await specification.edit(goal!.id, { after }, "user", goal!.seq);
  }

  /** A started plan `p` with its only wave in `stage` behind the goal of the plan `upstream`, whose wave is in `upstreamStage`. */
  async planBehindWave(upstreamStage: WaveStage, stage: WaveStage = "queued"): Promise<{ id: string; waveId: string; upstreamWaveId: string }> {
    const upstream = await this.startedPlan("upstream");
    const upstreamWaveId = await this.wave(upstream.store, upstreamStage, { tag: "upstream/w" });
    const { id, store } = await this.startedPlan("p");
    await this.link("p", "specification-1: its API");
    return { id, waveId: await this.wave(store, stage), upstreamWaveId };
  }

  /** Adds a store in the new repository `other` to the started plan `id`, without a wave or a specification. */
  async otherStore(id: string): Promise<{ repo: string; store: string }> {
    const repo = repoOnMain("other");
    return { repo, store: await startPlanByHand(this.repo, id, repo) };
  }

  /** A started plan with an unmerged specification, that asks for the architect its `other` store still needs. */
  async unmergedPlanBesideArchitect(planName: string): Promise<{ id: string; store: string; otherStore: string }> {
    const { id, store } = await this.startedPlan(planName);
    await this.wave(store, "merged", { specifications: [] });
    await this.wave(store, "cancelled", { tag: `${planName}/cancelled` });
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
    return { id, store: await startPlanByHand(this.repo, id) };
  }

  /** A wave of `store` in `stage`, serving every specification of its plan unless `specifications` says otherwise. */
  async wave(store: string, stage: WaveStage, overrides: { tag?: string; createdAt?: string; specifications?: string[]; goal?: string } = {}): Promise<string> {
    const planName = basename(store);
    const items = await this.brainstorm.logs.specification.query((item) => item.plan_name === planName);
    const id = crypto.randomUUID();
    await createWave(declaration(id, { repo: this.repo, plan: store, tag: `${planName}/w`, specifications: items.map((item) => item.id), ...overrides }));
    await appendWaveEvent(id, { kind: "stage", stage, reason: null });
    return id;
  }

  /** A started plan `p` whose wave `p/w` stands still, orchestrated with a `goal`, and whose wave `p/next` is queued behind it. */
  async planWithStandstill(wave: { goal?: string } = {}): Promise<{ id: string; store: string; standingId: string }> {
    const { id, store } = await this.startedPlan("p");
    const standingId = await this.wave(store, "building", wave);
    await standStill(standingId);
    const next = await this.specification("p", "", ["specification-1"]);
    await this.wave(store, "queued", { tag: "p/next", specifications: [next] });
    return { id, store, standingId };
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

  /** The waves of the plan stores as JSON holds them, so that a first read equals one from the kept file. */
  async storeWaves() {
    const wavesOfStore = await planStoreWaves(await lookBrainstorm(this.brainstorm));
    return [...wavesOfStore].map(([store, waves]) => ({ store, waves: asJson(waves) }));
  }

  async standingOf(id: string) {
    const look = await lookBrainstorm(this.brainstorm);
    const standings = await planStandings(this.brainstorm, look, await planStoreWaves(look));
    expect([...standings.keys()]).toEqual(look.logs.plan.items.map((item) => item.id));
    return standings.get(id)!;
  }

  /** The tags of the waves `ids`, sorted. */
  async tagsOf(ids: readonly string[]): Promise<string[]> {
    const waves = [...(await planStoreWaves(await lookBrainstorm(this.brainstorm))).values()].flat();
    return ids.map((id) => waves.find(({ fold }) => fold.id === id)!.fold.tag).sort();
  }
}

const asJson = <T>(value: T): T => JSON.parse(JSON.stringify(value));

/** Expects each store's waves to be those of `listWaves`: an open one with its whole fold, an ended one with equal kept fields. */
async function expectListedWaves(storeWaves: Awaited<ReturnType<World["storeWaves"]>>): Promise<void> {
  for (const { store, waves } of storeWaves) {
    const listed = await listWaves({ plan: store });
    expect(waves.map((wave) => wave.fold.id)).toEqual(listed.map((wave) => wave.fold.id));
    for (const [index, wave] of waves.entries()) {
      const { declaration, fold } = listed[index]!;
      if (!("hasGoal" in wave.fold)) {
        expect(wave).toEqual({ declaration, fold });
        continue;
      }
      const { hasGoal, ...keptFold } = wave.fold;
      expect(hasGoal).toBe(fold.goal !== undefined);
      expect({ declaration, fold }).toMatchObject({ declaration: wave.declaration, fold: keptFold });
    }
  }
}

type Case = {
  name: string;
  /** Writes the case and answers the id of the plan to judge. */
  arrange(world: World): Promise<string>;
  state: WorkState;
  /** Parts of the sentence; absent: `why` is null. */
  why?: string[];
  /** Absent: null. */
  cause?: WorkCause;
  /** The tags of the waves in `waitsFor`, sorted; absent: none. */
  waitsFor?: string[];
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
    cause: "start_refused",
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
    cause: "start_refused",
    async arrange(world) {
      git(world.repo, "branch", "p");
      return world.plan("p");
    },
  },
  {
    name: "approved, its start refused without a committed factory.yaml on the checked-out branch",
    state: "stuck",
    why: ["branch main has no factory.yaml"],
    cause: "start_refused",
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
    cause: "child_cancelled",
    waitsFor: ["p/cancelled"],
    isStarted: true,
    async arrange(world) {
      const { id, store } = await world.startedPlan("p");
      await world.wave(store, "merged", { specifications: [] });
      await world.wave(store, "cancelled", { tag: "p/cancelled" });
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
    cause: "child_cancelled",
    waitsFor: ["p/cancelled"],
    isStarted: true,
    async arrange(world) {
      const { id, store } = await world.startedPlan("p");
      await world.wave(store, "merged");
      await world.wave(store, "cancelled", { tag: "p/cancelled", specifications: [await world.specification("p")] });
      return id;
    },
  },
  {
    name: "a store without waves after a failed architect turn",
    state: "stuck",
    why: ["no agent slot"],
    cause: "architect_failed",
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
    cause: "architect_failed",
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
    cause: "child_cancelled",
    waitsFor: ["p/cancelled"],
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
    cause: "child_cancelled",
    waitsFor: ["p/cancelled"],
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
    cause: "repository_missing",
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
  { name: "its landing failed without a fix wave", state: "stuck", why: ["the gate is red"], cause: "landing_failed", isStarted: true, arrange: async (world) => (await world.failedPlan("p")).id },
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
    name: "not started, its goal linked to one of a landed plan and one of a draft",
    state: "ready",
    after: [link("plan-1", true, "its store"), link("plan-2", false)],
    async arrange(world) {
      const { store } = await world.startedPlan("landed");
      const waveId = await world.wave(store, "building");
      const landed = git(world.repo, "rev-parse", "main");
      await appendWaveEvent(waveId, { kind: "merge", from: "f".repeat(40), to: landed, ref: landed });
      await appendWaveEvent(waveId, { kind: "stage", stage: "merged", reason: null });
      await appendPlanEvent(store, { kind: "landed", target: "main", commit: landed });
      await world.plan("draft", { approved: "no" });
      const id = await world.plan("p");
      await world.link("p", "specification-1: its store", "specification-2");
      return id;
    },
  },
  {
    name: "its only wave queued behind a wave at work of another plan",
    state: "waiting",
    why: ["upstream/w", "plan upstream"],
    cause: "dependency",
    waitsFor: ["upstream/w"],
    after: [link("plan-1", false, "its API")],
    isStarted: true,
    arrange: async (world) => (await world.planBehindWave("building")).id,
  },
  {
    name: "a chain of its waves behind a wave of another plan",
    state: "waiting",
    why: ["it waits for wave upstream/w of plan upstream"],
    cause: "dependency",
    waitsFor: ["upstream/w"],
    after: [link("plan-1", false, "its API")],
    isStarted: true,
    async arrange(world) {
      const { id } = await world.planBehindWave("building");
      const last = await world.specification("p", "", ["specification-2"]);
      await world.wave(`${basename(world.repo)}/p`, "queued", { tag: "p/last", specifications: [last] });
      return id;
    },
  },
  {
    name: "one wave queued behind another plan, another at work",
    state: "running",
    after: [link("plan-1", false, "its API")],
    isStarted: true,
    async arrange(world) {
      const { id } = await world.planBehindWave("building");
      await world.wave(`${basename(world.repo)}/p`, "building", { tag: "p/other", specifications: [await world.specification("p")] });
      return id;
    },
  },
  {
    name: "its wave queued behind a built one, so it starts",
    state: "running",
    after: [link("plan-1", false, "its API")],
    isStarted: true,
    async arrange(world) {
      const { id, upstreamWaveId } = await world.planBehindWave("building");
      await appendWaveEvent(upstreamWaveId, { kind: "stage", stage: "building", reason: null, built: true });
      return id;
    },
  },
  {
    name: "its built wave behind an unmerged one",
    state: "waiting",
    why: ["upstream/w"],
    cause: "dependency",
    waitsFor: ["upstream/w"],
    after: [link("plan-1", false, "its API")],
    isStarted: true,
    async arrange(world) {
      const { id, waveId, upstreamWaveId } = await world.planBehindWave("building", "building");
      for (const built of [waveId, upstreamWaveId]) await appendWaveEvent(built, { kind: "stage", stage: "building", reason: null, built: true });
      return id;
    },
  },
  {
    name: "merged, its landing held back by a wave that has not landed",
    state: "waiting",
    why: ["upstream/w"],
    cause: "dependency",
    waitsFor: ["upstream/w"],
    after: [link("plan-1", false, "its API")],
    isStarted: true,
    arrange: async (world) => (await world.planBehindWave("reviewing", "merged")).id,
  },
  ...(["cancelled", "blocked"] as const).map((stage): Case => ({
    name: `its wave queued behind a ${stage} one`,
    state: "stuck",
    why: ["upstream/w", "plan upstream"],
    cause: stage === "cancelled" ? "dependency_lost" : "dependency_stuck",
    waitsFor: ["upstream/w"],
    after: [link("plan-1", false, "its API")],
    isStarted: true,
    arrange: async (world) => (await world.planBehindWave(stage)).id,
  })),
  {
    name: "its waves queued behind one at work, a blocked and a cancelled one",
    state: "stuck",
    why: ["blocked/w", "cancelled/w"],
    cause: "dependency_lost",
    waitsFor: ["blocked/w", "cancelled/w", "upstream/w"],
    after: [link("plan-1", false, "its API"), link("plan-3", false), link("plan-4", false)],
    isStarted: true,
    async arrange(world) {
      const { id } = await world.planBehindWave("building");
      const stopped: string[] = [];
      for (const stage of ["blocked", "cancelled"] as const) {
        const { store } = await world.startedPlan(stage);
        const goal = await world.specification(stage);
        await world.wave(store, stage, { specifications: [goal] });
        stopped.push(goal);
      }
      const last = await world.specification("p", "", stopped);
      await world.wave(`${basename(world.repo)}/p`, "queued", { tag: "p/last", specifications: [last] });
      return id;
    },
  },
  {
    name: "its wave queued behind a deleted goal",
    state: "stuck",
    why: ["specification-1", "deleted"],
    cause: "dependency_lost",
    isStarted: true,
    async arrange(world) {
      const { id } = await world.planBehindWave("building");
      await world.brainstorm.logs.specification.purge("specification-1", "user");
      return id;
    },
  },
  {
    name: "a wave that stands still and one queued behind it",
    state: "stuck",
    why: ["p/w stands still", "task b can never start"],
    cause: "child_stuck",
    waitsFor: ["p/w"],
    isStarted: true,
    arrange: async (world) => (await world.planWithStandstill()).id,
  },
  {
    name: "a wave that stands still beside one at work",
    state: "running",
    isStarted: true,
    async arrange(world) {
      const { id, store } = await world.planWithStandstill();
      await world.wave(store, "building", { tag: "p/other", specifications: [] });
      return id;
    },
  },
  {
    name: "a wave that stands still beside a goal that may get its wave",
    state: "running",
    isStarted: true,
    async arrange(world) {
      const { id } = await world.planWithStandstill();
      await world.specification("p");
      return id;
    },
  },
  {
    name: "a wave that stands still, its orchestrator still to be told",
    state: "running",
    isStarted: true,
    arrange: async (world) => (await world.planWithStandstill({ goal: "GOAL" })).id,
  },
  {
    name: "a wave that stands still, its orchestrator told",
    state: "stuck",
    why: ["p/w stands still"],
    cause: "child_stuck",
    waitsFor: ["p/w"],
    isStarted: true,
    async arrange(world) {
      const { id, standingId } = await world.planWithStandstill({ goal: "GOAL" });
      const { view } = await lookWave(standingId);
      await appendWaveEvent(standingId, { kind: "told", count: 0, standstill: view.standstill!.since });
      return id;
    },
  },
  {
    name: "its only wave blocked",
    state: "stuck",
    why: ["p/w is blocked: gates"],
    cause: "child_stuck",
    waitsFor: ["p/w"],
    isStarted: true,
    async arrange(world) {
      const { id, store } = await world.startedPlan("p");
      await appendWaveEvent(await world.wave(store, "building"), { kind: "stage", stage: "blocked", reason: "gates" });
      return id;
    },
  },
  {
    name: "its only wave rejected, its orchestrator still to rule on it",
    state: "running",
    isStarted: true,
    async arrange(world) {
      const { id, store } = await world.startedPlan("p");
      await appendWaveEvent(await world.wave(store, "building", { goal: "GOAL" }), { kind: "stage", stage: "blocked", reason: "rejected" });
      return id;
    },
  },
  {
    name: "a goal without a wave behind a goal without one in another repository",
    state: "waiting",
    why: ["specification-2", "plan upstream", "has no wave yet"],
    cause: "dependency",
    after: [link("plan-1", false)],
    isStarted: true,
    async arrange(world) {
      const { repo } = await world.otherStore((await world.startedPlan("upstream")).id);
      const linked = await world.specification("upstream", repo);
      const { id } = await world.startedPlan("p");
      await world.link("p", linked);
      return id;
    },
  },
];

test("planStoreWaves holds for each store what listWaves answers for it, an ended wave by its kept fields", async () => {
  const world = await World.create();
  const [first, second, empty] = [await world.startedPlan("first"), await world.startedPlan("second"), await world.startedPlan("empty")];
  const later = await world.wave(first.store, "building", { tag: "first/later", createdAt: "2026-01-02T00:00:00.000Z" });
  const earlier = await world.wave(first.store, "building", { tag: "first/earlier", createdAt: "2026-01-01T00:00:00.000Z", goal: "its goal" });
  await appendWaveEvents(earlier, [
    { kind: "tasks", tasks: [{ key: "a", title: "feat: a", request: "r", after: [], id: crypto.randomUUID() }] },
    { kind: "conflict", phase: "sync", key: "a", head: "abc", onto: "def", files: ["a.txt"], from: { kind: "target" } },
    { kind: "merge", from: "abc", to: "def", ref: "refs/waves/earlier" },
    { kind: "stage", stage: "merged", reason: null },
  ]);
  const kept = await world.wave(second.store, "queued", { tag: "second/kept" });
  await removeWave(await world.wave(second.store, "merged", { tag: "second/removed" }));

  const firstRead = await world.storeWaves();
  expect(firstRead.map(({ store, waves }) => [store, waves.map((wave) => wave.fold.id)])).toEqual([[first.store, [earlier, later]], [second.store, [kept]], [empty.store, []]]);
  await expectListedWaves(firstRead);
  const keptText = readFileSync(planWavesFile(), "utf8");
  expect(await world.storeWaves()).toEqual(firstRead);
  // The second read took the ended wave from the file: it added nothing to it.
  expect(readFileSync(planWavesFile(), "utf8")).toBe(keptText);

  // An earlier release let an ended wave's specifications change.
  await appendWaveEvent(earlier, { kind: "update", specifications: [] });
  await appendWaveEvent(later, { kind: "stage", stage: "cancelled", reason: null });
  for (let read = 0; read < 2; read++) {
    const waves = await world.storeWaves();
    expect(waves[0]!.waves.map(({ fold }) => [fold.stage, fold.specifications])).toEqual([["merged", []], ["cancelled", ["specification-1"]]]);
    await expectListedWaves(waves);
  }
  makeUnreadable(earlier);
  await expect(world.storeWaves()).rejects.toThrow(UnreadableWave);
  await removeWave(earlier);
  expect((await world.storeWaves())[0]!.waves.map((wave) => wave.fold.id)).toEqual([later]);
});

/** The file that keeps the ended waves of plan stores. */
function planWavesFile(): string {
  const index = join(wavesDir(), "index");
  return join(index, readdirSync(index).find((name) => name.startsWith("plan-waves-"))!);
}

test("planStoreWaves answers the same over a kept file that is cut short or holds a record of another shape", async () => {
  const world = await World.create();
  const { store } = await world.startedPlan("p");
  const id = await world.wave(store, "merged");
  await world.wave(store, "cancelled", { tag: "p/cancelled" });
  const answer = await world.storeWaves();
  const keptText = readFileSync(planWavesFile(), "utf8");
  const damages = [keptText.slice(0, -20), keptText.slice(0, 20), "", `${keptText}${JSON.stringify({ id, stage: "cancelled" })}\n`];
  for (const damaged of damages) {
    writeFileSync(planWavesFile(), damaged);
    for (let read = 0; read < 3; read++) expect(await world.storeWaves()).toEqual(answer);
  }
});

test("planStoreWaves throws on an unreadable wave of a store it is asked for, not on one of another store", async () => {
  const world = await World.create();
  const { store } = await world.startedPlan("p");
  const readable = await world.wave(store, "building");
  const other = await world.startedPlan("other");
  const unreadable = await world.wave(other.store, "building");
  makeUnreadable(unreadable);
  const { plan } = world.brainstorm.logs;
  const nameStores = async (stores: string[]) => plan.edit(other.id, { factory_plans: stores }, "factory", (await plan.get(other.id))!.seq);

  await nameStores([]);
  const wavesOfStore = await planStoreWaves(await lookBrainstorm(world.brainstorm));
  expect([...wavesOfStore].map(([name, waves]) => [name, waves.map((wave) => wave.fold.id)])).toEqual([[store, [readable]]]);

  await nameStores([other.store]);
  await expect(planStoreWaves(await lookBrainstorm(world.brainstorm))).rejects.toThrow(UnreadableWave);
  // The fixture's cleanup lists every wave, which an unreadable one refuses.
  await removeWave(unreadable);
});

for (const { name, arrange, state, why, cause = null, waitsFor = [], after = [], isStarted = false } of CASES) {
  test(`a plan is ${state}: ${name}`, async () => {
    const world = await World.create();
    const standing = await world.standingOf(await arrange(world));
    expect(standing).toMatchObject({ state, cause, after, isStarted });
    expect(await world.tagsOf(standing.waitsFor)).toEqual(waitsFor);
    if (why === undefined) expect(standing.why).toBeNull();
    for (const part of why ?? []) expect(standing.why).toContain(part);
  });
}
