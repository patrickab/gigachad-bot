/** How far each upstream of a wave or plan is, and which waves have one as upstream (`wave-links.ts`), on real repositories, plan stores and brainstorm records. */
import { describe, expect } from "bun:test";
import { writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { caseTests, git } from "../base/base-test-kit.ts";
import type { WaveDeclaration } from "../answers.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { goalUpstreams } from "../plan/plan-startable.ts";
import { appendPlanEvent, readPlanState } from "../plan/plan-state.ts";
import { createPlanStore } from "../plan/plan-store.ts";
import { makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { linksByGoal, type UpstreamState } from "../wave-graph/goal-links.ts";
import { upstreamsHolding, upstreamText } from "../wave-graph/upstreams.ts";
import { planUpstreams, wavesLinkedTo, waveUpstreams } from "./wave-links.ts";
import type { WaveFold } from "./wave-record.ts";
import { appendWaveEvent, createWave, listWaves, readWave, removeWave, UnreadableWave } from "./wave-store.ts";
import { declaration, makeUnreadable } from "./wave-test-kit.ts";

useCoreFixture();
const test = caseTests();

/** A repository whose brainstorm has started the plans `p`, of the dependent, and `q`. */
class World {
  private declaredCount = 0;
  private constructor(readonly repo: string) {}

  static async create(): Promise<World> {
    const repo = makeRepo();
    for (const name of ["p", "q"]) await createPlanStore(repo, name, repo, undefined);
    return new World(repo);
  }

  async goal(plan: string, after: string[] = [], repo = ""): Promise<string> {
    const { logs } = await openBrainstorm(this.repo);
    return (await logs.specification.add({ plan_name: plan, title: "feat: a goal", after, repo }, "user")).id;
  }

  async plan(name: string, repo = this.repo) {
    return (await readPlanState(`${basename(repo)}/${name}`))!;
  }

  /** A wave of `plan` that serves `goals`, or names `after`; each is declared a second after the one before. */
  async wave(plan: string, goals: string[], after: string[] = [], repo = this.repo, overrides: Partial<WaveDeclaration> = {}): Promise<string> {
    const id = crypto.randomUUID();
    const { plan: store, branch: target } = await this.plan(plan, repo);
    const createdAt = `2026-01-01T00:00:${String(++this.declaredCount).padStart(2, "0")}.000Z`;
    const tag = `${plan}/w${this.declaredCount}`;
    await createWave(declaration(id, { repo, plan: store, tag, branch: `${target}-w${this.declaredCount}`, target, createdAt, specifications: goals, after, base: git(repo, "rev-parse", target), ...overrides }));
    return id;
  }

  async stage(id: string, stage: "building" | "merged" | "cancelled", built?: true): Promise<void> {
    await appendWaveEvent(id, { kind: "stage", stage, reason: null, ...(built ? { built } : {}) });
  }

  /** The wave's one commit merges into its plan's branch, with its history or squashed as an earlier release did. */
  async merge(id: string, form: "history" | "squashed" = "history"): Promise<void> {
    const { branch, target, plan, tag } = (await readWave(id)).fold;
    const { worktree } = (await readPlanState(plan!))!;
    const ref = `refs/factory/waves/${tag}`;
    const from = git(worktree, "rev-parse", "HEAD");
    git(worktree, "checkout", "--quiet", "-b", branch);
    writeFileSync(join(worktree, `${branch}.txt`), "work\n");
    git(worktree, "add", "-A");
    git(worktree, "commit", "--quiet", "-m", "feat: work");
    git(worktree, "update-ref", ref, "HEAD");
    git(worktree, "checkout", "--quiet", target);
    mergeInto(worktree, branch, form);
    await appendWaveEvent(id, { kind: "merge", from, to: git(worktree, "rev-parse", "HEAD"), ref });
    await this.stage(id, "merged");
  }

  /** The plan lands on `main`. */
  async land(plan: string, form: "history" | "squashed" = "history"): Promise<void> {
    mergeInto(this.repo, plan, form);
    await appendPlanEvent(`${basename(this.repo)}/${plan}`, { kind: "landed", target: "main", commit: git(this.repo, "rev-parse", "HEAD"), wavesReadAt: "2026-02-01T00:00:00.000Z" });
  }

  async fold(id: string): Promise<WaveFold> {
    return (await readWave(id)).fold;
  }
}

function mergeInto(checkout: string, branch: string, form: "history" | "squashed"): void {
  if (form === "history") {
    git(checkout, "merge", "--quiet", "--no-ff", "-m", `merge ${branch}`, branch);
    return;
  }
  git(checkout, "merge", "--quiet", "--squash", branch);
  git(checkout, "commit", "--quiet", "-m", `squash ${branch}`);
}

type Row = {
  name: string;
  /** The plan of the upstream goal; the dependent is of `p`. */
  plan: "p" | "q";
  /** Brings the upstream goal's wave where the row wants it; answers the id of its current wave, null for none. */
  arrange: (world: World, goal: string) => Promise<string | null>;
  state: UpstreamState;
  holds: string[];
};

const ROWS: Row[] = [
  { name: "without a wave", plan: "q", arrange: async () => null, state: "no_wave", holds: ["start", "merge", "land"] },
  { name: "whose wave is building", plan: "q", arrange: (world, goal) => world.wave("q", [goal]), state: "open", holds: ["start", "merge", "land"] },
  {
    name: "built, also after a fix sent it back to building", plan: "q", state: "built", holds: ["merge", "land"],
    arrange: async (world, goal) => {
      const id = await world.wave("q", [goal]);
      await world.stage(id, "building", true);
      await world.stage(id, "building");
      return id;
    },
  },
  { name: "merged into the dependent's own plan", plan: "p", arrange: (world, goal) => mergedWave(world, "p", goal), state: "merged", holds: [] },
  { name: "merged into another plan", plan: "q", arrange: (world, goal) => mergedWave(world, "q", goal), state: "merged", holds: ["land"] },
  { name: "of another plan that landed", plan: "q", arrange: (world, goal) => landedWave(world, goal, "history", "history"), state: "held", holds: [] },
  { name: "squashed into the dependent's own plan", plan: "p", arrange: (world, goal) => mergedWave(world, "p", goal, "squashed"), state: "merged", holds: [] },
  { name: "squashed into another plan that has not landed", plan: "q", arrange: (world, goal) => mergedWave(world, "q", goal, "squashed"), state: "open", holds: ["start", "merge", "land"] },
  { name: "squashed into another plan that landed", plan: "q", arrange: (world, goal) => landedWave(world, goal, "squashed", "history"), state: "held", holds: [] },
  { name: "of another plan that landed squashed", plan: "q", arrange: (world, goal) => landedWave(world, goal, "squashed", "squashed"), state: "held", holds: [] },
  { name: "cancelled", plan: "q", arrange: cancelledWave, state: "cancelled", holds: ["start", "merge", "land"] },
  {
    name: "replaced after a cancel", plan: "q", state: "built", holds: ["merge", "land"],
    arrange: async (world, goal) => {
      await cancelledWave(world, goal);
      const replacement = await world.wave("q", [goal]);
      await world.stage(replacement, "building", true);
      return replacement;
    },
  },
];

async function mergedWave(world: World, plan: string, goal: string, form?: "history" | "squashed"): Promise<string> {
  const id = await world.wave(plan, [goal]);
  await world.merge(id, form);
  return id;
}

async function landedWave(world: World, goal: string, waveForm: "history" | "squashed", planForm: "history" | "squashed"): Promise<string> {
  const id = await mergedWave(world, "q", goal, waveForm);
  await world.land("q", planForm);
  return id;
}

async function cancelledWave(world: World, goal: string): Promise<string> {
  const id = await world.wave("q", [goal]);
  await world.stage(id, "cancelled");
  return id;
}

const STEPS = ["start", "merge", "land"] as const;

describe("the upstream goal of a wave and of its plan", () => {
  for (const { name, plan, arrange, state, holds } of ROWS) test(name, async () => {
    const world = await World.create();
    const upstreamGoal = await world.goal(plan);
    const goal = await world.goal("p", [`${upstreamGoal}: its result`]);
    const dependent = await world.wave("p", [goal]);
    const upstreamWave = await arrange(world, upstreamGoal);

    const upstreams = await waveUpstreams(await world.fold(dependent));

    expect(upstreams.map(({ wave, ...upstream }) => ({ ...upstream, wave: wave?.id ?? null }))).toEqual([
      { link: { id: upstreamGoal, reason: "its result" }, wave: upstreamWave, planName: plan, state, isSameRepository: true, isSamePlan: plan === "p" },
    ]);
    expect(STEPS.filter((step) => upstreamsHolding(step, upstreams).length > 0)).toEqual(holds as typeof STEPS[number][]);
    expect(await planUpstreams(await world.plan("p"))).toEqual(upstreams);
    // A view hands in the waves it read, whichever they are.
    expect(await waveUpstreams(await world.fold(dependent), await listWaves({ scope: "open" }))).toEqual(upstreams);
  });

  test("deleted: it holds back every step and is named by its id", async () => {
    const world = await World.create();
    const upstreamGoal = await world.goal("q");
    const dependent = await world.wave("p", [await world.goal("p", [upstreamGoal])]);
    const { logs } = await openBrainstorm(world.repo);
    await logs.specification.perform("user", "purge", { id: upstreamGoal }, "user");

    const [upstream] = await waveUpstreams(await world.fold(dependent));

    expect(upstream).toMatchObject({ state: "deleted", wave: null, planName: null });
    expect(upstreamText(upstream!)).toContain(upstreamGoal);
  });

  test("in another repository: built, then merged there without a landing", async () => {
    const world = await World.create();
    const library = makeRepo(true, "library");
    await createPlanStore(library, "q", world.repo, undefined);
    const upstreamGoal = await world.goal("q", [], library);
    const dependent = await world.wave("p", [await world.goal("p", [upstreamGoal])]);
    const upstreamWave = await world.wave("q", [upstreamGoal], [], library);
    const look = async () => (await waveUpstreams(await world.fold(dependent)))[0]!;

    await world.stage(upstreamWave, "building", true);
    expect(await look()).toMatchObject({ state: "built", isSameRepository: false, isSamePlan: false });
    expect(upstreamsHolding("start", [await look()])).toHaveLength(1);
    await world.merge(upstreamWave);
    expect(await look()).toMatchObject({ state: "merged" });
    expect(upstreamsHolding("land", [await look()])).toEqual([]);
  });

  test("one that cannot be read is open in a view and throws for who acts on it", async () => {
    const world = await World.create();
    const upstreamGoal = await world.goal("q");
    const dependent = await world.wave("p", [await world.goal("p", [upstreamGoal])]);
    const broken = await world.wave("q", [upstreamGoal]);
    makeUnreadable(broken);
    const fold = await world.fold(dependent);

    expect(await waveUpstreams(fold, [await readWave(dependent)])).toMatchObject([{ state: "open", wave: null }]);
    await expect(waveUpstreams(fold)).rejects.toThrow(UnreadableWave);
    // The fixture's cleanup lists every wave, which an unreadable one refuses.
    await removeWave(broken);
  });

  test("whose code the target holds hands no dependency on", async () => {
    const world = await World.create();
    const upstreamGoal = await world.goal("q");
    const goal = await world.goal("p", [upstreamGoal]);
    const dependencies = [{ repo: "/library", commit: "a-commit" }];
    const upstreamWave = await world.wave("q", [upstreamGoal], [], world.repo, { dependencies });
    const { logs } = await openBrainstorm(world.repo);
    const inherited = async () => (await goalUpstreams(await world.plan("p"), [goal], linksByGoal(await logs.specification.state()))).get(goal)!.inherited;

    await world.merge(upstreamWave);
    expect(await inherited()).toEqual(dependencies);
    await world.land("q");
    expect(await inherited()).toEqual([]);
  });

  test("links among the goals of one wave are none of its upstreams, but the plan's", async () => {
    const world = await World.create();
    const first = await world.goal("p");
    const second = await world.goal("p", [first]);
    const wave = await world.wave("p", [first, second]);
    expect(await waveUpstreams(await world.fold(wave))).toEqual([]);
    expect((await planUpstreams(await world.plan("p"))).map(({ link }) => link.id)).toEqual([first]);
  });
});

test("a wave without goals has the waves its record names; one that serves goals does not", async () => {
  const world = await World.create();
  const named = await world.wave("p", []);
  await world.merge(named);
  const fixWave = await world.wave("p", [], [named]);
  const servingWave = await world.wave("p", [await world.goal("p")], [named]);
  expect(await waveUpstreams(await world.fold(fixWave))).toMatchObject([{ link: { id: named, reason: null }, planName: "p", state: "merged", isSameRepository: true, isSamePlan: true }]);
  expect(await waveUpstreams(await world.fold(servingWave))).toEqual([]);
});

test("a named wave that was removed counts as merged for a started dependent, as deleted for a queued one", async () => {
  const world = await World.create();
  const removed = await world.wave("p", []);
  const started = await world.wave("p", [], [removed]);
  const queued = await world.wave("p", [], [removed]);
  await appendWaveEvent(started, { kind: "start", base: git(world.repo, "rev-parse", "p") });
  await removeWave(removed);

  expect(await waveUpstreams(await world.fold(started))).toMatchObject([{ state: "merged", wave: null }]);
  expect(await waveUpstreams(await world.fold(queued))).toMatchObject([{ state: "deleted", wave: null }]);
});

test("the waves linked to one are the open ones waiting for it, also in other plans; a replaced wave has none", async () => {
  const world = await World.create();
  const upstreamGoal = await world.goal("q");
  const cancelled = await cancelledWave(world, upstreamGoal);
  const inOtherPlan = await world.wave("p", [await world.goal("p", [upstreamGoal])]);
  const inSamePlan = await world.wave("q", [await world.goal("q", [upstreamGoal])]);
  await world.stage(await world.wave("p", [await world.goal("p", [upstreamGoal])]), "cancelled");
  await world.wave("p", [await world.goal("p")]);
  const linkedTo = async (id: string) => (await wavesLinkedTo(await world.fold(id), await listWaves({ scope: "open" }))).map((fold) => fold.id);

  expect(await linkedTo(cancelled)).toEqual([inOtherPlan, inSamePlan]);
  const replacement = await world.wave("q", [upstreamGoal]);
  expect(await linkedTo(cancelled)).toEqual([]);
  expect(await linkedTo(replacement)).toEqual([inOtherPlan, inSamePlan]);
});
