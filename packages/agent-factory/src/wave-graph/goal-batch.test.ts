// The pure batch rules: the record writes a batch ends in, and the faults that refuse it.
import { expect, test } from "bun:test";
import type { Item } from "memory-store";
import { batchFaults, goalEdits, type GoalEdit, type GraphChange } from "./goal-batch.ts";

/** A specification record; without `after` it is one written before the field existed. */
const goal = (id: string, plan_name: string, fields: { after?: string[]; from?: string[] } = {}): Item =>
  ({ id, plan_name, seq: 1, at: "", by: "", from: [], ...fields }) as unknown as Item;

const link = (goal: string, to: string, reason = "needs it"): GraphChange => ({ op: "link", goal, to, reason });
const unlink = (goal: string, to: string, reason = "no need"): GraphChange => ({ op: "unlink", goal, to, reason });
const move = (goal: string, plan: string, reason = "belongs there"): GraphChange => ({ op: "move", goal, plan, reason });

const planNames = new Map([["plan-1", "p"], ["plan-2", "q"]]);

test("the edits of a batch", () => {
  const cases: [string, Item[], GraphChange[], GoalEdit[]][] = [
    [
      "a link",
      [goal("s-1", "p", { after: ["s-2"] }), goal("s-2", "p"), goal("s-3", "p")],
      [link("s-1", "s-3")],
      [{ id: "s-1", data: { after: ["s-2", "s-3: needs it"] }, reason: "needs it" }],
    ],
    [
      "a replaced reason keeps the order, one edit per goal",
      [goal("s-1", "p", { after: ["s-2: old", "s-3"] }), goal("s-2", "p"), goal("s-3", "p")],
      [link("s-1", "s-2", "new"), unlink("s-1", "s-3")],
      [{ id: "s-1", data: { after: ["s-2: new"] }, reason: "new; no need" }],
    ],
    [
      "an unlink of an implied link",
      [goal("s-1", "p", { from: ["s-2", "s-3"] }), goal("s-2", "p"), goal("s-3", "p")],
      [unlink("s-1", "s-2")],
      [{ id: "s-1", data: { after: ["s-3"] }, reason: "no need" }],
    ],
    [
      "a move",
      [goal("s-1", "p", { after: [] })],
      [move("s-1", "plan-2")],
      [{ id: "s-1", data: { plan_name: "q" }, reason: "belongs there" }],
    ],
    [
      "a turned link",
      [goal("s-1", "p", { after: ["s-2"] }), goal("s-2", "p", { after: [] })],
      [link("s-2", "s-1"), unlink("s-1", "s-2")],
      [
        { id: "s-2", data: { after: ["s-1: needs it"] }, reason: "needs it" },
        { id: "s-1", data: { after: [] }, reason: "no need" },
      ],
    ],
    [
      "two linked goals moved together",
      [goal("s-1", "p", { after: ["s-2"] }), goal("s-2", "p", { after: [] }), goal("s-3", "q", { after: ["s-1"] }), goal("s-4", "p", { after: [] })],
      [move("s-1", "plan-2"), move("s-2", "plan-2")],
      [
        { id: "s-1", data: { plan_name: "q" }, reason: "belongs there" },
        { id: "s-2", data: { plan_name: "q" }, reason: "belongs there" },
      ],
    ],
    [
      "a move writes out the implied links of the goal and of its old and new neighbours",
      [
        goal("s-1", "p", { from: ["s-4"] }),
        goal("s-2", "p"),
        goal("s-3", "p", { from: ["s-1"] }),
        goal("s-4", "q"),
        goal("s-5", "q", { from: ["s-1"] }),
      ],
      [move("s-1", "plan-2")],
      [
        { id: "s-1", data: { plan_name: "q", after: [] }, reason: "belongs there" },
        { id: "s-3", data: { after: ["s-1"] }, reason: "belongs there" },
        { id: "s-5", data: { after: [] }, reason: "belongs there" },
      ],
    ],
    [
      "a link of a moved goal starts from its present links",
      [goal("s-1", "p", { from: ["s-2"] }), goal("s-2", "p"), goal("s-3", "q")],
      [link("s-1", "s-3"), move("s-1", "plan-2")],
      [{ id: "s-1", data: { plan_name: "q", after: ["s-2", "s-3: needs it"] }, reason: "belongs there; needs it" }],
    ],
  ];
  for (const [name, specifications, changes, edits] of cases) {
    expect({ name, ...goalEdits(specifications, changes, planNames) }).toEqual({ name, edits, faults: [] });
  }
});

test("the faults of a batch by the records", () => {
  const specifications = [goal("s-1", "p", { after: ["s-2"] }), goal("s-2", "p"), goal("s-3", "q"), goal("s-4", "p")];
  const cases: [string, GraphChange[], RegExp[]][] = [
    ["a loop between goals", [link("s-2", "s-1")], [/goals .*loop/]],
    ["a loop between plans", [link("s-2", "s-3"), link("s-3", "s-4")], [/plans .*loop/]],
    ["an unlink of a missing link", [unlink("s-2", "s-1")], [/s-2 has no link to s-1/]],
    ["a move to the same plan", [move("s-1", "plan-1")], [/s-1 already is in the plan p/]],
    ["an unknown upstream", [link("s-1", "s-2: x")], [/s-2: x names no live specification/]],
    [
      "every fault",
      [link("s-9", "s-1"), move("s-8", "plan-9"), unlink("s-2", "s-1"), link("s-4", "s-4")],
      [/s-8 names no live/, /plan-9 names no plan/, /s-9 names no live/, /s-2 has no link/, /s-4 cannot wait for itself/],
    ],
  ];
  for (const [name, changes, expected] of cases) {
    const { faults } = goalEdits(specifications, changes, planNames);
    expect({ name, faults }).toEqual({ name, faults: expected.map((pattern) => expect.stringMatching(pattern)) });
  }
});

test("which batches are malformed", () => {
  const cases: [string, GraphChange[], RegExp[]][] = [
    ["sound, a turned link included", [link("s-1", "s-2"), unlink("s-2", "s-1"), move("s-1", "plan-2")], []],
    ["empty", [], [/empty/]],
    ["a blank reason", [link("s-1", "s-2", "  ")], [/blank/]],
    ["a multi-line reason", [move("s-1", "plan-2", "first\nsecond")], [/one line/]],
    ["a link added and removed", [link("s-1", "s-2"), unlink("s-1", "s-2")], [/two changes set the link s-1 -> s-2/]],
    ["a goal moved twice", [move("s-1", "plan-1"), move("s-1", "plan-2")], [/two changes set the plan of s-1/]],
  ];
  for (const [name, changes, expected] of cases) {
    const faults = batchFaults(changes);
    expect({ name, faults }).toEqual({ name, faults: expected.map((pattern) => expect.stringMatching(pattern)) });
  }
});
