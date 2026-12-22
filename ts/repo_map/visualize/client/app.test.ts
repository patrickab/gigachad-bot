/** Tests of the app store's pure transition: which events a fragment change produces, and what a graph reload keeps. */
import { expect, test } from "bun:test";
import type { FragmentTarget } from "../client-lib.ts";
import { type ExplorerEvent, type ExplorerState, type SelectionSource, transition } from "./app.ts";
import { baseGraph, fileNode, withNodes } from "./test-fixtures.ts";

const shownState: ExplorerState = {
  repositories: [],
  repository: "repo",
  graph: baseGraph,
  selectedId: "a.ts",
  theme: "dark",
  loadError: null,
};

test.each<[string, FragmentTarget, SelectionSource, ExplorerEvent[]]>([
  ["an unchanged fragment produces nothing", { repository: "repo", selectedId: "a.ts" }, "url", []],
  ["another node is a selection with its source", { repository: "repo", selectedId: "b.ts" }, "canvas", [{ kind: "selection", source: "canvas" }]],
  ["a fragment change from the browser is a selection from the url", { repository: "repo", selectedId: "/" }, "url", [{ kind: "selection", source: "url" }]],
  ["clearing the selection is a selection", { repository: "repo", selectedId: null }, "url", [{ kind: "selection", source: "url" }]],
  ["another repository is a repository change", { repository: "other", selectedId: "a.ts" }, "url", [{ kind: "repository" }]],
  ["the start view is a repository change", { repository: null, selectedId: null }, "url", [{ kind: "repository" }]],
])("navigate: %s", (_case, target, source, events) => {
  expect(transition(shownState, { kind: "navigate", target, source }).events).toEqual(events);
});

test("a repository change drops the graph and takes the selection the fragment names", () => {
  const target = { repository: "other", selectedId: "x.ts" };
  const { state } = transition(shownState, { kind: "navigate", target, source: "url" });

  expect(state.repository).toBe("other");
  expect(state.selectedId).toBe("x.ts");
  expect(state.graph).toBeNull();
});

test("the first graph is no reload; a later one is a reload that keeps a selection still naming a node", () => {
  const entered = transition(shownState, { kind: "navigate", target: { repository: "other", selectedId: "a.ts" }, source: "url" }).state;
  const firstLoad = transition(entered, { kind: "graph", graph: baseGraph });
  const reloadedGraph = withNodes([...baseGraph.nodes, fileNode("c.ts")]);
  const reload = transition(firstLoad.state, { kind: "graph", graph: reloadedGraph });

  expect(firstLoad.events).toEqual([{ kind: "graph", isReload: false }]);
  expect(reload.events).toEqual([{ kind: "graph", isReload: true }]);
  expect(reload.state.selectedId).toBe("a.ts");
  expect(reload.state.graph?.nodes.some((node) => node.id === reload.state.selectedId)).toBe(true);
});

test("an unchanged load error or theme produces nothing", () => {
  expect(transition(shownState, { kind: "loadError", message: null }).events).toEqual([]);
  expect(transition(shownState, { kind: "theme", theme: "dark" }).events).toEqual([]);
  expect(transition(shownState, { kind: "loadError", message: "gone" }).events).toEqual([{ kind: "loadError" }]);
});
