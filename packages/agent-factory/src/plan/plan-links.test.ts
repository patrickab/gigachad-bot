/**
 * Links between plans turned into links of their goals (`plan-links.ts`), over a brainstorm in the wave fixture's home:
 * which goals get which links, and what happens to a plan link that cannot be turned.
 */
import { expect } from "bun:test";
import { appendFileSync, mkdirSync } from "node:fs";
import { basename, join } from "node:path";
import { git } from "../base/base-test-kit.ts";
import { createWave, readWave } from "../wave/wave-store.ts";
import { caseDir, commit, declaration, useWaveFixture } from "../wave/wave-test-kit.ts";
import { openBrainstorm } from "./brainstorm.ts";
import { tellDroppedPlanLinks, turnPlanLinks } from "./plan-links.ts";
import { appendPlanEvent } from "./plan-state.ts";

const test = useWaveFixture();

/** A brainstorm whose plans and goals a case writes. */
async function world() {
  process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
  const repo = join(caseDir, "repo");
  mkdirSync(repo);
  git(repo, "init", "--quiet", "-b", "main");
  commit(repo, "factory.yaml", "gates: []\n", "init");
  const brainstorm = await openBrainstorm(repo);
  const { logs } = brainstorm;
  const goal = async (planName: string, after: string[] = []) => (await logs.specification.add({ plan_name: planName, title: "feat: a", after }, "user")).id;
  const plan = async (planName: string, after: string[] = []) => (await logs.plan.add({ plan_name: planName, approved: "yes", after }, "user")).id;
  const goalLinks = async (): Promise<Record<string, string[] | undefined>> => Object.fromEntries((await logs.specification.state()).map((item) => [item.id, item.after]));
  const planLinks = async (id: string) => (await logs.plan.get(id))!.after;
  const waveNotes = async (waveId: string) => (await readWave(waveId)).events.flatMap((event) => (event.kind === "note" ? [event.text] : []));
  const firstWave = async (): Promise<string> => {
    const id = crypto.randomUUID();
    await createWave(declaration(id, { repo, specifications: [] }));
    return id;
  };
  return { repo, brainstorm, goal, plan, goalLinks, planLinks, waveNotes, firstWave };
}

test("the first goals of the plan link to the last goals of the other with the link's reason; a second run changes nothing", async () => {
  const { brainstorm, goal, plan, goalLinks, planLinks } = await world();
  const base = await goal("upstream");
  const [endA, endB] = [await goal("upstream", [base]), await goal("upstream", [base])];
  const [startA, startB] = [await goal("p"), await goal("p")];
  const last = await goal("p", [startA]);
  const id = await plan("p", [`${await plan("upstream")}: needs its API`]);

  await turnPlanLinks(brainstorm);
  const turned = [`${endA}: needs its API`, `${endB}: needs its API`];
  expect(await goalLinks()).toEqual({ [base]: [], [endA]: [base], [endB]: [base], [startA]: turned, [startB]: turned, [last]: [startA] });
  expect(await planLinks(id)).toEqual([]);

  const seq = await brainstorm.logs.specification.lastSeq();
  await turnPlanLinks(brainstorm);
  // A run cut off after the goals' links were written finds the plan's line again.
  await brainstorm.logs.plan.edit(id, { after: ["plan-1: needs its API"] }, "factory", (await brainstorm.logs.plan.get(id))!.seq);
  await turnPlanLinks(brainstorm);
  expect(await brainstorm.logs.specification.lastSeq()).toBe(seq);
  expect(await planLinks(id)).toEqual([]);
});

test("a goal stored without after keeps the links its from implies", async () => {
  const { brainstorm, goal, plan, goalLinks } = await world();
  const upstream = await goal("upstream");
  const base = await goal("p");
  // A record of a release without the field: its line has no `after`.
  const stored = { seq: 3, at: "", by: "user", op: "add", id: "specification-3", data: { plan_name: "p", title: "feat: old", repo: "", from: [base], today: [], requirements: [], constraints: [], priority: 0 } };
  appendFileSync(brainstorm.logs.specification.file, `${JSON.stringify(stored)}\n`);
  const last = await goal("later");
  await plan("p", [await plan("upstream")]);
  await plan("later", ["plan-2"]);

  await turnPlanLinks(brainstorm);

  // The old goal builds on `base` by its `from`: it is no first goal of its plan, and the only last one.
  expect(await goalLinks()).toEqual({ [upstream]: [], [base]: [upstream], "specification-3": undefined, [last]: ["specification-3"] });
});

test("a link to a landed plan goes without a link of goals", async () => {
  const { repo, brainstorm, goal, plan, goalLinks, planLinks } = await world();
  const [landedGoal, ownGoal] = [await goal("landed"), await goal("p")];
  const landed = await plan("landed");
  const store = `${basename(repo)}/landed`;
  await appendPlanEvent(store, { kind: "declared", repo, planName: "landed", branch: "landed", worktree: repo, target: "main", brainstormRepo: repo, origin: null });
  await appendPlanEvent(store, { kind: "landed", target: "main", commit: "abc" });
  await brainstorm.logs.plan.edit(landed, { factory_plans: [store] }, "factory", (await brainstorm.logs.plan.get(landed))!.seq);
  const id = await plan("p", [landed]);

  await turnPlanLinks(brainstorm);

  expect(await goalLinks()).toEqual({ [landedGoal]: [], [ownGoal]: [] });
  expect(await planLinks(id)).toEqual([]);
});

test("a link to a plan without goals stays until the plan has a first wave, is told there and dropped", async () => {
  const { brainstorm, goal, plan, planLinks, waveNotes, firstWave } = await world();
  await goal("p");
  const empty = await plan("empty");
  const id = await plan("p", [`${empty}: its schema`]);

  await turnPlanLinks(brainstorm);
  expect(await planLinks(id)).toEqual([`${empty}: its schema`]);

  const waveId = await firstWave();
  await tellDroppedPlanLinks(brainstorm, id, waveId);
  await tellDroppedPlanLinks(brainstorm, id, waveId);
  expect(await waveNotes(waveId)).toEqual([expect.stringContaining(`${empty}: its schema`)]);
  expect(await planLinks(id)).toEqual([]);
});

test("a fulfilled link a started plan still names is dropped without being told", async () => {
  const { repo, brainstorm, goal, plan, planLinks, waveNotes, firstWave } = await world();
  await goal("p");
  const landed = await plan("landed");
  const store = `${basename(repo)}/landed`;
  await appendPlanEvent(store, { kind: "declared", repo, planName: "landed", branch: "landed", worktree: repo, target: "main", brainstormRepo: repo, origin: null });
  await appendPlanEvent(store, { kind: "landed", target: "main", commit: "abc" });
  await brainstorm.logs.plan.edit(landed, { factory_plans: [store] }, "factory", (await brainstorm.logs.plan.get(landed))!.seq);
  const id = await plan("p", [landed]);

  const waveId = await firstWave();
  await tellDroppedPlanLinks(brainstorm, id, waveId);

  expect(await waveNotes(waveId)).toEqual([]);
  expect(await planLinks(id)).toEqual([]);
});

test("a link that would close a loop is told and dropped, and keeps no other link from being turned", async () => {
  const { brainstorm, goal, plan, goalLinks, planLinks, waveNotes, firstWave } = await world();
  const own = await goal("p");
  const [behind, free] = [await goal("behind", [own]), await goal("free")];
  const [behindPlan, freePlan] = [await plan("behind"), await plan("free")];
  const id = await plan("p", [behindPlan, freePlan]);

  await turnPlanLinks(brainstorm);
  expect(await goalLinks()).toEqual({ [own]: [free], [behind]: [own], [free]: [] });
  expect(await planLinks(id)).toEqual([behindPlan]);

  const waveId = await firstWave();
  await tellDroppedPlanLinks(brainstorm, id, waveId);
  expect(await waveNotes(waveId)).toEqual([expect.stringContaining("loop")]);
  expect(await planLinks(id)).toEqual([]);
});
