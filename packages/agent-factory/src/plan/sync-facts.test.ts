/** Which commits count as a wave's merge or a plan's landing (`landedCommits` of `sync-facts.ts`), over a temp factory home. */
import { expect } from "bun:test";
import { caseTests } from "../base/base-test-kit.ts";
import { useCoreFixture } from "../task/core-test-kit.ts";
import { appendWaveEvents, createWave, RECENT_WAVES_MS } from "../wave/wave-store.ts";
import { declaration, uuid } from "../wave/wave-test-kit.ts";
import { appendPlanEvent } from "./plan-state.ts";
import { landedCommits } from "./sync-facts.ts";

useCoreFixture();
const test = caseTests();

const REPO = "/work/app";
/** Another repository whose plan stores have the same names. */
const NAMESAKE = "/archive/app";
const PLAN = "app/plan";
const LONG_AGO = new Date(Date.now() - 2 * RECENT_WAVES_MS).toISOString();

const { isWaveMerge, isPlanLanding } = landedCommits;

async function declarePlan(repo: string): Promise<void> {
  await appendPlanEvent(PLAN, { kind: "declared", repo, planName: "plan", branch: "plan", worktree: repo, target: "main", brainstormRepo: repo, origin: null });
}

async function landPlan(commit: string): Promise<void> {
  await appendPlanEvent(PLAN, { kind: "landed", target: "main", commit });
}

async function declareWave(id: string, repo: string): Promise<void> {
  await createWave(declaration(id, { repo, tag: `t/${id}`, plan: PLAN, origin: "another-session" }));
}

async function mergeWave(id: string, commit: string, at: string): Promise<void> {
  await appendWaveEvents(id, [
    { at, kind: "merge", from: "base", to: commit },
    { at, kind: "stage", stage: "merged", reason: null },
  ]);
}

test("the merge of a wave and the landing of a plan that ended long ago are known, for their own repository only", async () => {
  await declarePlan(REPO);
  await declareWave(uuid(1), REPO);
  await mergeWave(uuid(1), "merged", LONG_AGO);
  await landPlan("landed");
  // A wave of the namesake that names the same plan store.
  await declareWave(uuid(2), NAMESAKE);
  await mergeWave(uuid(2), "merged-by-namesake", LONG_AGO);

  // The second look answers from what the first one kept.
  for (const look of [1, 2]) {
    const cases: [repo: string, commit: string, wave: boolean, plan: boolean][] = [
      [REPO, "merged", true, false],
      [REPO, "landed", false, true],
      [REPO, "merged-by-namesake", false, false],
      [REPO, "any-other", false, false],
      [NAMESAKE, "merged", false, false],
      [NAMESAKE, "landed", false, false],
      [NAMESAKE, "merged-by-namesake", true, false],
    ];
    for (const [repo, commit, wave, plan] of cases) {
      expect([look, repo, commit, await isWaveMerge(repo, commit), await isPlanLanding(repo, commit)]).toEqual([look, repo, commit, wave, plan]);
    }
  }
});

test("a wave that merges and a plan that lands after a lookup are found by the next", async () => {
  await declarePlan(REPO);
  await declareWave(uuid(1), REPO);
  expect([await isWaveMerge(REPO, "merged"), await isPlanLanding(REPO, "landed")]).toEqual([false, false]);

  await mergeWave(uuid(1), "merged", new Date().toISOString());
  expect([await isWaveMerge(REPO, "merged"), await isPlanLanding(REPO, "landed")]).toEqual([true, false]);

  await landPlan("landed");
  expect(await isPlanLanding(REPO, "landed")).toBe(true);
});
