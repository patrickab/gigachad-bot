/** The text of the `insights` answer's card. */
import { expect, test } from "bun:test";
import { ANSWER_SAMPLES } from "../answer-samples.ts";
import { insightsCard } from "./insights-card.ts";

test("the insights card says what stands out, a line per finding", () => {
  const sample = ANSWER_SAMPLES.insights;
  const finding = { key: "costPerTask", tone: "worse" as const, title: "A merged task costs $3.00, 50% more than before", detail: "Before: $2.00.", waves: [] };
  const summary = { ...sample.summary!, from: "2025-03-24", baselineFrom: "2025-02-24", isTooSmall: false, findings: [finding] };

  expect(insightsCard({ ...sample, summary }).text).toContain(
    "Stands out since 2025-03-24, against 2025-02-24 to then:\nworse: A merged task costs $3.00, 50% more than before. Before: $2.00.\n",
  );
  expect(insightsCard({ ...sample, summary: null }).text).not.toContain("Stands out");
});
