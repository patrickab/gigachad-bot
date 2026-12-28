/** The text of the `insights` answer's card. */
import { expect, test } from "bun:test";
import { ANSWER_SAMPLES } from "../answer-samples.ts";
import { insightsCard } from "./insights-card.ts";

const UNKNOWN_MEASURES = {
  ...ANSWER_SAMPLES.insights.measures![0]!, release: null, releases: [], startToMergeMs: null, workMs: null, cost: null, orchestratorCost: null, reviewCost: null, wakeUps: null,
};

test("the insights card says what stands out, a line per finding", () => {
  const sample = ANSWER_SAMPLES.insights;
  const finding = { key: "costPerTask", tone: "worse" as const, title: "A merged task costs $3.00, 50% more than before", detail: "Before: $2.00.", waves: [] };
  const summary = { ...sample.summary!, from: "2025-03-24", baselineFrom: "2025-02-24", isTooSmall: false, findings: [finding] };

  expect(insightsCard({ ...sample, summary }).text).toContain(
    "Stands out since 2025-03-24, against 2025-02-24 to then:\nworse: A merged task costs $3.00, 50% more than before. Before: $2.00.\n",
  );
  expect(insightsCard({ ...sample, summary: null }).text).not.toContain("Stands out");
});

test("a wave's text shows its measures, an unknown figure as unknown", () => {
  const sample = ANSWER_SAMPLES.insights;
  const { wave, tag, plan } = UNKNOWN_MEASURES;
  const text = insightsCard({ ...sample, scope: { kind: "wave", wave, tag, plan }, comparison: null, measures: [UNKNOWN_MEASURES] }).text;
  expect(text).toContain("Start to merge: unknown, without waiting for earlier waves unknown;");
  expect(text).toContain("Cost: unknown, orchestrator unknown, reviews unknown; release unknown;");
  expect(text).toContain("Wake-ups: unknown");
});

test("the card names plan, week, cause, count and time of the standstills, or that none is recorded", () => {
  const sample = ANSWER_SAMPLES.insights;
  const textOf = (standstills: typeof sample.standstills) => insightsCard({ ...sample, standstills }).text!;

  const figure = { plan: "app/plan", week: "2025-03-24", cause: "task_stopped" as const, count: 2, ms: 22_200_000 };
  const text = textOf({ coveredWaves: 5, uncoveredWaves: 3, figures: [figure] });
  expect(text).toContain("Standstills: 2, 6h10m (5 waves, unknown for 3 that predate the run facts), by plan, week and cause:\n  app/plan, week of 2025-03-24, task_stopped: 2, 6h10m\n");
  expect(textOf({ coveredWaves: 5, uncoveredWaves: 0, figures: [] })).toContain("Standstills: none recorded (5 waves)\n");
  expect(textOf({ coveredWaves: 0, uncoveredWaves: 3, figures: [] })).toContain("Standstills: unknown (0 waves, unknown for 3 that predate the run facts)\n");
});

test("an unknown hand-over count reads as unknown, not as 0", () => {
  const unknown = { expected: 2, accepted: 2, missing: null, malformed: null, refused: null, failed: 0 };
  const text = insightsCard({ ...ANSWER_SAMPLES.insights, handOvers: { planner: { text: unknown, tool: null } } }).text!;
  expect(text).toContain("planner text: expected 2, accepted 2, missing unknown, malformed unknown, refused unknown, failed 0\n");
  expect(text).not.toContain("planner tool");
});

test("over all waves the text does not grow with the measures; a split puts the comparison first, an empty side unknown", () => {
  const sample = ANSWER_SAMPLES.insights;
  const textOf = (count: number) => insightsCard({ ...sample, comparison: null, measures: Array.from({ length: count }, () => UNKNOWN_MEASURES) }).text;
  expect(textOf(50)).toBe(textOf(0));

  const emptyGroup = { coderModels: null, waves: 0, startToMergeMs: null, workMs: null, queuedMs: null, mergeHoldMs: null, cost: null, orchestratorCost: null, reviewCost: null, wakeUps: null, reviews: [] };
  const text = insightsCard({ ...sample, comparison: { ...sample.comparison!, before: [emptyGroup] } }).text!;
  expect(text.startsWith("Merged waves before -> after release ")).toBe(true);
  expect(text).toContain("All waves: 0 waves -> 1 wave\n  start to merge: unknown -> 30m (30m to 30m, n 1)\n");
});
