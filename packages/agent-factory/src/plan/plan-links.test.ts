/** The lines of a plan's `after` (`plan-links.ts`): what a line says, and which written lists are refused. */
import { expect, test } from "bun:test";
import type { Item } from "memory-store";
import { planLinksOf, requirePlanLinks } from "./plan-links.ts";

const plan = (id: string, after?: string[]): Item => ({ id, seq: 1, at: "", by: "user", plan_name: `name-of-${id}`, ...(after === undefined ? {} : { after }) });

/** plan-3 waits for plan-2, which waits for plan-1; plan-4 links to a plan deleted since. */
const PLANS = [plan("plan-1"), plan("plan-2", ["plan-1"]), plan("plan-3", ["plan-2: builds on it"]), plan("plan-4", ["plan-9"])];

const ACCEPTED: { line: string; reason: string | null }[] = [
  { line: "plan-1", reason: null },
  { line: "plan-1: needs its store: the new one ", reason: "needs its store: the new one" },
  { line: "plan-1:  ", reason: null },
];
for (const { line, reason } of ACCEPTED) {
  test(`the line ${JSON.stringify(line)} is accepted with the reason ${JSON.stringify(reason)}`, () => {
    requirePlanLinks("plan-4", [line], PLANS);
    expect(planLinksOf(plan("plan-4", [line]))).toEqual([{ id: "plan-1", reason }]);
  });
}

test("a record without after has no links, and one linking to a deleted plan keeps them", () => {
  expect(planLinksOf(PLANS[0]!)).toEqual([]);
  expect(planLinksOf(PLANS[3]!)).toEqual([{ id: "plan-9", reason: null }]);
});

const REFUSED: { name: string; id: string; after: string[]; named: string[] }[] = [
  { name: "the plan itself", id: "plan-1", after: ["plan-1"], named: ["plan-1"] },
  { name: "no live plan", id: "plan-1", after: ["plan-9: gone"], named: ["plan-9"] },
  { name: "a record of another kind", id: "plan-1", after: ["idea-1"], named: ["idea-1"] },
  { name: "a loop of two", id: "plan-1", after: ["plan-2"], named: ["plan-1", "plan-2"] },
  { name: "a loop of three", id: "plan-1", after: ["plan-4", "plan-3"], named: ["plan-1", "plan-2", "plan-3"] },
  { name: "an empty line", id: "plan-1", after: [""], named: [] },
  { name: "a reason without an id", id: "plan-1", after: [": because"], named: ["because"] },
  { name: "an id and text without a colon", id: "plan-3", after: ["plan-1 because"], named: ["plan-1 because"] },
  { name: "a plan twice", id: "plan-3", after: ["plan-1", "plan-1: again"], named: ["plan-1"] },
];
for (const { name, id, after, named } of REFUSED) {
  test(`links are refused: ${name}`, () => {
    let refusal: unknown;
    try {
      requirePlanLinks(id, after, PLANS);
    } catch (error) {
      refusal = error;
    }
    expect(refusal).toMatchObject({ code: "refused" });
    for (const part of named) expect((refusal as Error).message).toContain(part);
  });
}
