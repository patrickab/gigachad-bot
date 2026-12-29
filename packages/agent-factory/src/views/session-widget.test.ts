/** The session widget (`session-widget.ts`): its lines, clicks, scrolling and header over small hand-written trees. */
import { describe, expect, test } from "bun:test";
import { clicked, dragged, initialWidgetState, MIN_WIDGET_LINES, scrolled, windowed, widgetLines, type WidgetClick, type WidgetState, type WidgetView } from "./session-widget.ts";
import { NOW } from "./view-fixtures.ts";
import { factoryTree, LISTED_WINDOW, type FactoryTree, type TreeInput, type TreeRow } from "./view-rows.ts";

const identity = (_tone: string, text: string) => text;
const canvas = (width: number) => ({ width, frame: 0, paint: identity });
const NO_AGENTS = { rows: [], window: LISTED_WINDOW, foot: [], totals: [] };
const EMPTY_INPUT: TreeInput = { waves: [], plans: [], maps: {}, planIdentities: {}, others: [], ended: [], unknown: [], brainstorm: null, workspaces: [], window: LISTED_WINDOW, at: NOW };

function view(tree: FactoryTree, rulings = 0): WidgetView {
  return { tree, agents: NO_AGENTS, rulings };
}

/** A row named by its id, a single word; `over` sets what a case is about. */
function row(name: string, over: Partial<TreeRow> = {}): TreeRow {
  const empty = { mark: null, time: null, context: null, tier: null, count: null, type: null, prefix: "", description: "", step: "", facts: [], cost: null, status: "", open: true, detail: null, map: null, rows: [] };
  return { ...empty, id: name, kind: "task", name, ...over };
}

/** A row with rows and a detail, a row with a detail only, a row with neither, a row closed by default. */
const TREE: FactoryTree = {
  ...factoryTree(EMPTY_INPUT, NOW),
  now: [row("wave-a", { detail: { kind: "orchestrator", id: "a" }, rows: [row("coder-a", { detail: { kind: "task", id: "coder-a" } }), row("why-a")] })],
  plans: [row("plan-b", { open: false, rows: [row("wave-b")] })],
  history: [row("wave-c", { detail: { kind: "orchestrator", id: "c" } })],
};

/** Each line below the header: its group's or row's name and what a click on it does. */
function shownLines(state: WidgetState): [string, ...WidgetClick[]][] {
  const lines = widgetLines(view(TREE), state, canvas(200)).slice(1);
  return lines.map((line) => [line.text.match(/[A-Za-z][\w-]*/)![0], ...line.clicks.map((range) => range.click)]);
}

const toggle = (id: string): WidgetClick => ({ kind: "toggle", id });
const stateOf = (depth: WidgetState["depth"], ...toggled: string[]): WidgetState => ({ ...initialWidgetState(), depth, toggled: new Set(toggled) });

describe("widgetLines", () => {
  test.each<[string, WidgetState, string[]]>([
    ["default depth", stateOf("default"), ["Now", "wave-a", "coder-a", "why-a", "Plans", "plan-b", "History"]],
    ["default depth, toggled", stateOf("default", "#now", "plan-b", "#history"), ["Now", "Plans", "plan-b", "wave-b", "History", "wave-c"]],
    ["depth all", stateOf("all"), ["Now", "wave-a", "coder-a", "why-a", "Plans", "plan-b", "wave-b", "History", "wave-c"]],
    ["depth all, toggled", stateOf("all", "wave-a"), ["Now", "wave-a", "Plans", "plan-b", "wave-b", "History", "wave-c"]],
    ["depth none", stateOf("none"), ["Now", "Plans", "History"]],
    ["depth none, toggled", stateOf("none", "#plans"), ["Now", "Plans", "plan-b", "History"]],
  ])("shows the open rows at %s", (_name, state, names) => {
    expect(shownLines(state).map(([name]) => name)).toEqual(names);
  });

  test("a click on a line toggles a group or a row with rows, opens a leaf's detail and turns the depth on the header", () => {
    expect(shownLines(stateOf("all"))).toEqual([
      ["Now", toggle("#now")],
      ["wave-a", toggle("wave-a")],
      ["coder-a", { kind: "detail", detail: { kind: "task", id: "coder-a" }, name: "coder-a" }],
      ["why-a"],
      ["Plans", toggle("#plans")],
      ["plan-b", toggle("plan-b")],
      ["wave-b"],
      ["History", toggle("#history")],
      ["wave-c", { kind: "detail", detail: { kind: "orchestrator", id: "c" }, name: "wave-c" }],
    ]);
    const header = widgetLines(view(TREE), initialWidgetState(), canvas(200))[0]!;
    expect(header.clicks.map((range) => range.click)).toEqual([{ kind: "depth" }]);
  });

  test("a click flips a toggle back and forth; the depth cycles and drops the toggles", () => {
    const toggledIn = clicked(initialWidgetState(), toggle("#history"));
    expect([...toggledIn.toggled]).toEqual(["#history"]);
    expect([...clicked(toggledIn, toggle("#history")).toggled]).toEqual([]);
    const depths = [clicked(toggledIn, { kind: "depth" })];
    depths.push(clicked(depths[0]!, { kind: "depth" }), clicked(clicked(depths[0]!, { kind: "depth" }), { kind: "depth" }));
    expect(depths.map((state) => state.depth)).toEqual(["all", "none", "default"]);
    expect(depths[0]!.toggled.size).toBe(0);
  });

  test("an empty view draws nothing, or the header and an idle Now while cards wait", () => {
    const empty = factoryTree(EMPTY_INPUT, NOW);
    expect(widgetLines(view(empty, 0), initialWidgetState(), canvas(120))).toEqual([]);
    const lines = widgetLines(view(empty, 2), initialWidgetState(), canvas(120));
    expect(lines.map((line) => line.text.trim().split("  ")[0])).toEqual(["Factory", "Now"]);
    expect(lines[0]!.clicks.map((range) => range.click)).toEqual([{ kind: "depth" }]);
  });
});
describe("windowed, scrolled and dragged", () => {
  const lines = Array.from({ length: 10 }, (_, index) => ({ text: `l${index}`, isWorking: false, clicks: [] }));
  const texts = (state: { height: number | null; scroll: number }) => windowed(lines, state).map((line) => line.text);
  const all = lines.map((line) => line.text);

  test.each([
    [null, 0, all],
    [20, 0, all],
    [4, 0, ["l0", "l1", "l2", "l3"]],
    [4, 3, ["l0", "l4", "l5", "l6"]],
    [4, 50, ["l0", "l7", "l8", "l9"]],
  ])("height %p scroll %p draws %p", (height, scroll, expected) => {
    expect(texts({ height, scroll })).toEqual(expected);
  });

  test("the wheel stays between the start and the hidden lines; no height, no change", () => {
    const state = { ...initialWidgetState(), height: 4 };
    expect(scrolled(state, -1, 10).scroll).toBe(0);
    expect(scrolled({ ...state, scroll: 5 }, 9, 10).scroll).toBe(6);
    expect(scrolled(state, 2, 10).scroll).toBe(2);
    const free = initialWidgetState();
    expect(scrolled(free, 3, 10)).toBe(free);
  });

  test("a drag grows by the rows moved up, within the minimum and maxLines", () => {
    const state = initialWidgetState();
    const from = { lines: 6, screenY: 10 };
    expect(dragged(state, from, 7, 8).height).toBe(8);
    expect(dragged(state, from, 30, 8).height).toBe(MIN_WIDGET_LINES);
    expect(dragged(state, from, 9, 8).height).toBe(7);
  });
});
