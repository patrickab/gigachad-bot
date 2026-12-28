// The pure link rules: reading stored lines, the faults of changed goals and what holds back a step.
import { expect, test } from "bun:test";
import type { Item } from "memory-store";
import { firstLoop, goalLinkLines, goalLinksOf, linkFaults, linkOf, linksHolding, pathBetween, type LinkStep, type UpstreamState } from "./goal-links.ts";

/** A specification record; without `after` it is one written before the field existed. */
const goal = (id: string, plan_name: string, fields: { after?: string[]; from?: string[] } = {}): Item =>
  ({ id, plan_name, seq: 1, at: "", by: "", from: [], ...fields }) as unknown as Item;

test("the links of a stored record", () => {
  const others = [goal("s-2", "p"), goal("s-3", "p"), goal("s-4", "q")];
  const cases: [string, Item, [string, string | null][]][] = [
    ["stored lines, in order, with reasons", goal("s-1", "p", { after: ["s-4: its API: v2", "s-2"], from: ["s-3"] }), [["s-4", "its API: v2"], ["s-2", null]]],
    ["an empty after ignores from", goal("s-1", "p", { after: [], from: ["s-2"] }), []],
    ["without after: the specifications of its plan that from names", goal("s-1", "p", { from: ["decision-1", "s-3", "s-4", "s-9", "s-2"] }), [["s-3", null], ["s-2", null]]],
  ];
  for (const [name, specification, expected] of cases) {
    const links = goalLinksOf(specification, [specification, ...others]);
    expect({ name, links }).toEqual({ name, links: expected.map(([id, reason]) => ({ id, reason })) });
  }
});

test("written lines read back as the same links", () => {
  const links = [{ id: "s-1", reason: null }, { id: "s-2", reason: "needs it" }];
  expect(goalLinkLines(links).map(linkOf)).toEqual(links);
});

test("a malformed line is invalid", () => {
  for (const line of ["", "two words", ": no id"]) expect(() => linkOf(line)).toThrow(expect.objectContaining({ code: "invalid" }));
});

test("the path from one goal to another", () => {
  const links = new Map([["a", ["b", "c"]], ["b", ["a"]], ["c", ["d"]]]);
  const cases: [string, string, string[] | null][] = [
    ["a", "d", ["a", "c", "d"]],
    ["b", "d", ["b", "a", "c", "d"]],
    ["d", "a", null],
    ["a", "a", ["a"]],
  ];
  for (const [start, end, path] of cases) expect({ start, end, path: pathBetween(start, end, links) }).toEqual({ start, end, path });
});

test("the first loop of goals", () => {
  const cases: [string, [string, string[]][], string[] | null][] = [
    ["two ways to one goal are none", [["a", ["b", "c"]], ["b", ["d"]], ["c", ["d"]], ["d", []]], null],
    ["a goal that only leads into a loop is not named", [["a", ["b"]], ["b", ["c"]], ["c", ["b"]]], ["b", "c", "b"]],
    ["a goal linked to itself", [["a", ["a"]]], ["a", "a"]],
  ];
  for (const [name, links, loop] of cases) expect({ name, loop: firstLoop(new Map(links)) }).toEqual({ name, loop });
});

test("the faults of the links of changed goals", () => {
  const cases: [string, Item[], string[], RegExp[]][] = [
    ["sound links", [goal("s-1", "p", { after: ["s-2"] }), goal("s-2", "q", { after: [] })], ["s-1"], []],
    ["a malformed line", [goal("s-1", "p", { after: ["two words"] })], ["s-1"], [/s-1.*malformed/]],
    ["a goal named twice", [goal("s-1", "p", { after: ["s-2", "s-2: again"] }), goal("s-2", "p")], ["s-1"], [/s-2 twice/]],
    ["a link to itself", [goal("s-1", "p", { after: ["s-1"] })], ["s-1"], [/s-1 cannot wait for itself/]],
    ["no live specification", [goal("s-1", "p", { after: ["s-9"] })], ["s-1"], [/s-9, which names no live specification/]],
    [
      "a loop of goals, told once",
      [goal("s-1", "p", { after: ["s-2"] }), goal("s-2", "p", { after: ["s-3"] }), goal("s-3", "p", { after: ["s-1"] })],
      ["s-1", "s-2"],
      [/goals .*s-1 -> s-2 -> s-3 -> s-1/],
    ],
    [
      "a loop through a record without after",
      [goal("s-1", "p", { after: ["s-2"] }), goal("s-2", "p", { from: ["s-1"] })],
      ["s-1"],
      [/goals .*s-1 -> s-2 -> s-1/],
    ],
    [
      "a loop of plans whose goals form none",
      [goal("s-1", "p", { after: ["s-2"] }), goal("s-2", "q"), goal("s-3", "q", { after: ["s-4"] }), goal("s-4", "p")],
      ["s-1"],
      [/plans .*p -> q -> p \(links s-1 -> s-2, s-3 -> s-4\)/],
    ],
    [
      "a goal moved into a plan that closes a loop",
      [goal("s-1", "p", { after: ["s-2"] }), goal("s-2", "q"), goal("s-3", "q", { after: ["s-4"] }), goal("s-4", "p")],
      ["s-4"],
      [/plans .*q -> p -> q/],
    ],
    [
      "old faults elsewhere",
      [
        goal("s-1", "p", { after: ["s-2"] }),
        goal("s-2", "p"),
        goal("s-3", "q", { after: ["s-4", "s-9", "two words"] }),
        goal("s-4", "r", { after: ["s-3"] }),
      ],
      ["s-1"],
      [],
    ],
  ];
  for (const [name, specifications, changedIds, expected] of cases) {
    const faults = linkFaults(specifications, new Set(changedIds));
    expect({ name, faults }).toEqual({ name, faults: expected.map((pattern) => expect.stringMatching(pattern)) });
  }
});

test("which upstream states hold back a step", () => {
  const states: UpstreamState[] = ["no_wave", "open", "built", "merged", "held", "cancelled", "deleted"];
  const notBuilt: UpstreamState[] = ["no_wave", "open", "cancelled", "deleted"];
  const notMerged: UpstreamState[] = [...notBuilt, "built"];
  const notHeld: UpstreamState[] = [...notMerged, "merged"];
  const inPlan = { isSameRepository: true, isSamePlan: true };
  const acrossPlans = { isSameRepository: true, isSamePlan: false };
  const acrossRepositories = { isSameRepository: false, isSamePlan: false };
  const inPlanAcrossRepositories = { isSameRepository: false, isSamePlan: true };
  const cases: [LinkStep, { isSameRepository: boolean; isSamePlan: boolean }, UpstreamState[]][] = [
    ["start", inPlan, notBuilt],
    ["start", acrossPlans, notBuilt],
    ["start", acrossRepositories, notMerged],
    ["merge", inPlan, notMerged],
    ["merge", acrossPlans, notMerged],
    ["merge", acrossRepositories, notMerged],
    ["land", inPlan, notMerged],
    ["land", acrossPlans, notHeld],
    ["land", acrossRepositories, notMerged],
    ["land", inPlanAcrossRepositories, notMerged],
  ];
  for (const [step, where, expected] of cases) {
    const upstreams = states.map((state) => ({ link: { id: state, reason: null }, state, ...where }));
    const holding = linksHolding(step, upstreams).map((link) => link.id);
    expect({ step, where, holding: holding.sort() }).toEqual({ step, where, holding: [...expected].sort() });
  }
});
