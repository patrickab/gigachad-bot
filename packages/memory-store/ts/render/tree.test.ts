import { expect, test } from "bun:test";
import { renderTree, type TreeNode, type TreeRenderOptions } from "./tree.ts";

const nodes: TreeNode[] = [
  { path: "work", label: "work/", descriptor: "Work topics" },
  { path: "work/projects", descriptor: "" },
  { path: "work/projects/alpha", descriptor: "3 memories" },
  { path: "work/notes" },
  { path: "home", descriptor: "Private" },
];

test("renders labels, descriptors and two spaces per level in the order of nodes", () => {
  expect(renderTree(nodes)).toBe(
    [
      "- work/ — Work topics",
      "  - projects",
      "    - alpha — 3 memories",
      "  - notes",
      "- home — Private",
    ].join("\n") + "\n",
  );
});

test("renders no line for an ancestor missing from nodes and keeps the indent of its descendants", () => {
  expect(renderTree([{ path: "b/c" }, { path: "a" }])).toBe("  - c\n- a\n");
});

test("renders the empty string for no node", () => {
  expect(renderTree([])).toBe("");
});

test("renders no trailing space, also for an empty label", () => {
  const text = renderTree([{ path: "a", label: "" }, { path: "a/b", descriptor: "" }]);
  expect(text).toBe("- a\n  - b\n");
});

test("narrows to the shown nodes of under and depth without changing indents", () => {
  const cases: [TreeRenderOptions, string[]][] = [
    [{ under: "work/projects" }, ["work", "work/projects", "work/projects/alpha"]],
    [{ under: "work" }, ["work", "work/projects", "work/projects/alpha", "work/notes"]],
    [{ under: "work", depth: 1 }, ["work", "work/projects", "work/notes"]],
    [{ under: "work/projects", depth: 1 }, ["work", "work/projects", "work/projects/alpha"]],
    [{ under: "work/projects/alpha", depth: 1 }, ["work", "work/projects", "work/projects/alpha"]],
    [{ depth: 1 }, ["work", "home"]],
    [{ depth: 2 }, ["work", "work/projects", "work/notes", "home"]],
  ];
  for (const [options, shownPaths] of cases) {
    const expected = renderTree(nodes.filter((node) => shownPaths.includes(node.path)));
    expect(renderTree(nodes, options)).toBe(expected);
  }
});

test("renders a root node above the top level, also narrowed", () => {
  const rootNode: TreeNode = { path: "", label: "(root)", descriptor: "All topics" };
  const indentedTree = renderTree(nodes).replace(/^/gm, "  ").trimEnd();
  expect(renderTree([rootNode, ...nodes])).toBe(`- (root) — All topics\n${indentedTree}\n`);

  const cases: [TreeRenderOptions, string[]][] = [
    [{ depth: 1 }, ["- (root) — All topics", "  - work/ — Work topics", "  - home — Private"]],
    [{ under: "", depth: 1 }, ["- (root) — All topics", "  - work/ — Work topics", "  - home — Private"]],
    [{ under: "work/projects", depth: 1 }, ["- (root) — All topics", "  - work/ — Work topics", "    - projects", "      - alpha — 3 memories"]],
  ];
  for (const [options, lines] of cases) {
    expect(renderTree([rootNode, ...nodes], options)).toBe(`${lines.join("\n")}\n`);
  }
});

test("rejects invalid input and an unknown under", () => {
  const cases: [TreeNode[], TreeRenderOptions, string][] = [
    [[{ path: "a", label: "x\ny" }], {}, "invalid"],
    [[{ path: "a", descriptor: "x\ny" }], {}, "invalid"],
    [[{ path: "" }], {}, "invalid"],
    [[{ path: "a" }, { path: "a" }], {}, "invalid"],
    [[{ path: "a//b" }], {}, "invalid"],
    [[{ path: "a/" }], {}, "invalid"],
    [[{ path: "a" }], { depth: 0 }, "invalid"],
    [[{ path: "a" }], { under: "b" }, "not_found"],
  ];
  for (const [invalidNodes, options, code] of cases) {
    expect(() => renderTree(invalidNodes, options)).toThrow(expect.objectContaining({ name: "MemoryStoreError", code }));
  }
});
