/** Tests of the canvas's pure logic: signature, parents, sizes, layout, folding, aggregated edges, import neighbourhoods and label selection. */
import { expect, test } from "bun:test";
import type { MapEdge, MapGraph, MapNode } from "../types.ts";
import {
  type LabelBox,
  aggregateEdges,
  boxesOverlap,
  buildLayout,
  type CanvasLayout,
  type IndexEdge,
  descendantFileCounts,
  importAdjacency,
  neighbourhood,
  nodeRadius,
  parentIdOf,
  representatives,
  selectLabels,
  topologySignature,
} from "./canvas-lib.ts";
import { baseGraph, directoryNode, fileNode, note, withEdges, withNodes } from "./test-fixtures.ts";

test.each([
  ["same when states change", withNodes([directoryNode(""), fileNode("a.ts", { state: "stale" }), fileNode("b.ts", { state: "current" })]), true],
  ["same when summaries and notes change", withNodes([directoryNode(""), fileNode("a.ts", { summary: "A." }), fileNode("b.ts")].map(
    (node) => (node.kind === "file" ? { ...node, file: { ...node.file, note } } : node),
  )), true],
  ["same when the edges come in another order", withEdges([...baseGraph.edges].reverse()), true],
  ["differs when a node is added", withNodes([...baseGraph.nodes, fileNode("c.ts")]), false],
  ["differs when a node is removed", withNodes(baseGraph.nodes.slice(0, 2)), false],
  ["differs when a contains edge is added", withEdges([...baseGraph.edges, { kind: "contains", source: "/", target: "/" }]), false],
  ["differs when a contains edge is removed", withEdges(baseGraph.edges.slice(1)), false],
  ["differs when an imports edge is added", withEdges([...baseGraph.edges, { kind: "imports", source: "b.ts", target: "a.ts" }]), false],
  ["differs when an imports edge is removed", withEdges(baseGraph.edges.slice(0, 2)), false],
  ["differs when an edge changes its kind", withEdges([...baseGraph.edges.slice(0, 2), { kind: "contains", source: "a.ts", target: "b.ts" }]), false],
] as const)("topologySignature: %s", (_case, graph, isUnchanged) => {
  expect(topologySignature(graph) === topologySignature(baseGraph)).toBe(isUnchanged);
});

test("parentIdOf names the directory directly holding a node, and null for the root", () => {
  expect(parentIdOf(fileNode("README.md"))).toBe("/");
  expect(parentIdOf(fileNode("src/lib/b.ts"))).toBe("src/lib/");
  expect(parentIdOf(directoryNode("src/lib"))).toBe("src/");
  expect(parentIdOf(directoryNode(""))).toBeNull();
});

test("descendantFileCounts counts each file in every directory above it", () => {
  const nodes = [directoryNode(""), directoryNode("src"), fileNode("README.md"), fileNode("src/a.ts"), fileNode("src/lib/b.ts")];
  expect(Object.fromEntries(descendantFileCounts(nodes))).toEqual({ "/": 3, "src/": 2, "src/lib/": 1 });
});

test("nodeRadius grows with a file's size and a directory's file count, within bounds", () => {
  const small = nodeRadius(fileNode("a.ts", { bytes: 200 }), 0);
  const large = nodeRadius(fileNode("b.ts", { bytes: 40_000 }), 0);
  expect(small).toBeLessThan(large);
  expect(nodeRadius(fileNode("empty.ts", { bytes: 0 }), 0)).toBe(2.5);
  expect(nodeRadius(fileNode("lock.json", { bytes: 50_000_000 }), 0)).toBe(14);
  expect(nodeRadius(fileNode("unknown.ts"), 0)).toBe(4);
  expect(nodeRadius(directoryNode("src"), 1)).toBeLessThan(nodeRadius(directoryNode("src"), 300));
  expect(nodeRadius(directoryNode("src"), 1_000_000)).toBe(16);
});

// --- Layout, folding and aggregated edges -------------------------------------------------------

/** A tree with nested directories, files of several sizes and imports across and within directories. */
function treeGraph(): MapGraph {
  const directories = ["", "src", "src/lib", "src/ui", "docs"].map((path) => directoryNode(path));
  const filePaths = ["README.md", "src/main.ts", "src/lib/a.ts", "src/lib/b.ts", "src/lib/c.ts", "src/ui/view.ts", "src/ui/panel.ts", "docs/guide.md"];
  const files = filePaths.map((path, index) => fileNode(path, { bytes: 300 * (index + 1) ** 2 }));
  const nodes: MapNode[] = [...directories, ...files];
  const contains: MapEdge[] = nodes
    .filter((node) => node.path !== "")
    .map((node) => ({ kind: "contains", source: parentIdOf(node)!, target: node.id }));
  const imports: MapEdge[] = [
    ["src/main.ts", "src/lib/a.ts"],
    ["src/main.ts", "src/ui/view.ts"],
    ["src/ui/view.ts", "src/lib/a.ts"],
    ["src/ui/view.ts", "src/lib/b.ts"],
    ["src/ui/panel.ts", "src/lib/c.ts"],
    ["src/lib/a.ts", "src/lib/b.ts"],
  ].map(([source, target]) => ({ kind: "imports", source: source!, target: target! }));
  return { repository: "repo", nodes, edges: [...contains, ...imports], parseErrorFileCount: 0 };
}

/** A fixed permutation, so a failure reproduces. */
function shuffled<Item>(items: readonly Item[], seed: number): Item[] {
  const result = [...items];
  let state = seed;
  for (let index = result.length - 1; index > 0; index -= 1) {
    state = (state * 1_103_515_245 + 12_345) % 2_147_483_648;
    const other = state % (index + 1);
    [result[index], result[other]] = [result[other]!, result[index]!];
  }
  return result;
}

test("the layout is the same for the same graph whatever the order of its nodes and edges", () => {
  const graph = treeGraph();
  const positions = (input: MapGraph): Record<string, [number, number, number]> =>
    Object.fromEntries(buildLayout(input).nodes.map((node) => [node.id, [node.x, node.y, node.radius]]));
  const reference = positions(graph);
  for (const seed of [1, 2, 3]) {
    const reordered = { ...graph, nodes: shuffled(graph.nodes, seed), edges: shuffled(graph.edges, seed + 10) };
    expect(positions(reordered)).toEqual(reference);
  }
});

test("the layout nests every node inside its directory and overlaps no siblings", () => {
  const layout = buildLayout(treeGraph());
  for (const directory of layout.nodes) {
    const children = directory.children.map((index) => layout.nodes[index]!);
    for (const child of children) {
      expect(Math.hypot(child.x - directory.x, child.y - directory.y) + child.radius).toBeLessThanOrEqual(directory.radius + 1e-9);
    }
    for (const [position, first] of children.entries()) {
      for (const second of children.slice(position + 1)) {
        expect(Math.hypot(first.x - second.x, first.y - second.y)).toBeGreaterThanOrEqual(first.radius + second.radius - 1e-6);
      }
    }
  }
});

test.each([
  ["everything open", ["/", "src/", "src/lib/", "src/ui/", "docs/"]],
  ["only the root open", ["/"]],
  ["src open, its subdirectories folded", ["/", "src/"]],
  ["a subdirectory open inside a folded directory", ["/", "src/lib/"]],
])("folding with %s: each file stands for itself or its outermost folded directory", (_case, openIds) => {
  const layout = buildLayout(treeGraph());
  const openIndices = new Set(openIds.map((id) => layout.indexById.get(id)!));
  const representative = representatives(layout, (directory) => openIndices.has(directory));
  for (const [index, node] of layout.nodes.entries()) {
    if (node.kind !== "file") continue;
    const ancestors: number[] = [];
    for (let parent = node.parent; parent !== -1; parent = layout.nodes[parent]!.parent) ancestors.unshift(parent);
    const outermostFolded = ancestors.find((ancestor) => !openIndices.has(ancestor));
    expect(representative[index]).toBe(outermostFolded ?? index);
  }
});

test("aggregated edges count the imports between representatives and hold no self edges", () => {
  const layout = buildLayout(treeGraph());
  const index = (id: string): number => layout.indexById.get(id)!;
  const openIndices = new Set([index("/"), index("src/")]);
  const representative = representatives(layout, (directory) => openIndices.has(directory));
  const edges = aggregateEdges(layout.imports, representative);
  const counts = Object.fromEntries(edges.map((edge) => [`${layout.nodes[edge.source]!.id} → ${layout.nodes[edge.target]!.id}`, edge.count]));
  // a.ts → b.ts lies inside src/lib/ and vanishes; main.ts's and view.ts's imports merge per pair of representatives.
  expect(counts).toEqual({
    "src/main.ts → src/lib/": 1,
    "src/main.ts → src/ui/": 1,
    "src/ui/ → src/lib/": 3,
  });
  expect(edges.every((edge) => edge.source !== edge.target)).toBe(true);
  const total = edges.reduce((sum, edge) => sum + edge.count, 0);
  const crossingImports = layout.imports.filter((edge) => representative[edge.source] !== representative[edge.target]);
  expect(total).toBe(crossingImports.length);
});

// --- Import neighbourhood ------------------------------------------------------------------------------

/** The neighbourhood of `originId` as "id: direction hops", by id; the origin's own nodes are left out. */
function reachedById(layout: CanvasLayout, originId: string, maxHops: number, edges: readonly IndexEdge[] = layout.imports): Record<string, string> {
  const adjacency = importAdjacency(layout.nodes.length, edges);
  const { reached } = neighbourhood(layout, adjacency, layout.indexById.get(originId)!, maxHops);
  return Object.fromEntries([...reached].map(([index, neighbour]) => [layout.nodes[index]!.id, `${neighbour.direction} ${neighbour.hops}`]));
}

test.each([
  ["a file, 1 hop", "src/ui/view.ts", 1, { "src/lib/a.ts": "imports 1", "src/lib/b.ts": "imports 1", "src/main.ts": "importedBy 1" }],
  ["a file, 2 hops", "src/main.ts", 2, { "src/lib/a.ts": "imports 1", "src/ui/view.ts": "imports 1", "src/lib/b.ts": "imports 2" }],
  ["importers over 2 hops", "src/lib/b.ts", 2, { "src/lib/a.ts": "importedBy 1", "src/ui/view.ts": "importedBy 1", "src/main.ts": "importedBy 2" }],
  ["a directory stands for its files, imports within it left out", "src/lib/", 3, { "src/main.ts": "importedBy 1", "src/ui/view.ts": "importedBy 1", "src/ui/panel.ts": "importedBy 1" }],
  ["a directory without imports", "docs/", 2, {}],
])("neighbourhood of %s", (_case, originId, maxHops, expected) => {
  expect(reachedById(buildLayout(treeGraph()), originId, maxHops)).toEqual(expected);
});

test("neighbourhood terminates on an import cycle and marks a node reached both ways with its fewer hops", () => {
  const layout = buildLayout(treeGraph());
  const index = (id: string): number => layout.indexById.get(id)!;
  const cycle = [...layout.imports, { source: index("src/lib/b.ts"), target: index("src/main.ts") }];
  expect(reachedById(layout, "src/main.ts", 10, cycle)).toEqual({
    "src/lib/a.ts": "both 1",
    "src/lib/b.ts": "both 1",
    "src/ui/view.ts": "both 1",
  });
});

test("a neighbourhood of 1 hop is every node's direct imports and importers", () => {
  const layout = buildLayout(treeGraph());
  for (const [origin, node] of layout.nodes.entries()) {
    if (node.kind !== "file") continue;
    const imported = layout.imports.filter((edge) => edge.source === origin).map((edge) => edge.target);
    const importers = layout.imports.filter((edge) => edge.target === origin).map((edge) => edge.source);
    const direction = (other: number): string =>
      imported.includes(other) && importers.includes(other) ? "both" : imported.includes(other) ? "imports" : "importedBy";
    const expected = Object.fromEntries([...imported, ...importers].map((other) => [layout.nodes[other]!.id, `${direction(other)} 1`]));
    expect(reachedById(layout, node.id, 1)).toEqual(expected);
  }
});

test("neighbourhood edges lead from the origin along shortest paths, nearest first", () => {
  const layout = buildLayout(treeGraph());
  const adjacency = importAdjacency(layout.nodes.length, layout.imports);
  const { edges } = neighbourhood(layout, adjacency, layout.indexById.get("src/main.ts")!, 2);
  const described = edges.map((edge) => `${layout.nodes[edge.source]!.id} → ${layout.nodes[edge.target]!.id} ${edge.direction} ${edge.hops}`);
  expect(described.slice(0, 2).sort()).toEqual(["src/main.ts → src/lib/a.ts imports 1", "src/main.ts → src/ui/view.ts imports 1"]);
  expect(described.slice(2).sort()).toEqual(["src/lib/a.ts → src/lib/b.ts imports 2", "src/ui/view.ts → src/lib/b.ts imports 2"]);
});

// --- Labels -------------------------------------------------------------------------------------------

function box(key: string, left: number, top: number, priority: number, width = 40, height = 12): LabelBox {
  return { key, left, top, width, height, priority };
}

test("label selection keeps the more important of two overlapping labels and every label that overlaps none", () => {
  const selected = selectLabels([box("minor", 10, 10, 1), box("major", 30, 14, 5), box("apart", 300, 300, 0)]);
  expect(selected.map((label) => label.key).sort()).toEqual(["apart", "major"]);
});

test("label selection never returns two overlapping boxes", () => {
  const candidates = Array.from({ length: 400 }, (_, index) =>
    box(`label-${index}`, (index * 37) % 500, (index * 91) % 400, (index * 13) % 7, 20 + (index % 5) * 15, 10 + (index % 3) * 4),
  );
  const selected = selectLabels(candidates);
  expect(selected.length).toBeGreaterThan(0);
  for (const [position, first] of selected.entries()) {
    for (const second of selected.slice(position + 1)) expect(boxesOverlap(first, second)).toBe(false);
  }
});
