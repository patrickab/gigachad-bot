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
    [{ under: "work/projects/alpha", depth: 1 }, ["work", "work/projects", "work/projects/alpha"]],
    [{ depth: 1 }, ["work", "home"]],
    [{ depth: 2 }, ["work", "work/projects", "work/notes", "home"]],
  ];
  for (const [options, shownPaths] of cases) {
    const expected = renderTree(nodes.filter((node) => shownPaths.includes(node.path)));
    expect(renderTree(nodes, options)).toBe(expected);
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

// Fixtures: the texts repo-map renders today for the nodes of its own tests (ts/module-map/render.test.ts, ts/views/render.test.ts).
const moduleMapNodes: TreeNode[] = [
  { path: "README.md", descriptor: "How to install and use repo-map" },
  { path: "ts", label: "ts/" },
  { path: "ts/git.ts", descriptor: "! ★ Git helpers, the only place that starts git" },
  { path: "ts/module-map", label: "module-map/" },
  { path: "ts/module-map/tree.ts", descriptor: "~ The tree" },
  { path: "ts/module-map/render.ts", descriptor: "?" },
];

test("reproduces repo-map's module map byte for byte", () => {
  expect(renderTree(moduleMapNodes)).toBe(
    [
      "- README.md — How to install and use repo-map",
      "- ts/",
      "  - git.ts — ! ★ Git helpers, the only place that starts git",
      "  - module-map/",
      "    - tree.ts — ~ The tree",
      "    - render.ts — ?",
    ].join("\n") + "\n",
  );
});

test("reproduces repo-map's narrow maps of a directory and of the root byte for byte", () => {
  expect(renderTree(moduleMapNodes, { under: "ts", depth: 1 })).toBe(
    "- ts/\n  - git.ts — ! ★ Git helpers, the only place that starts git\n  - module-map/\n",
  );
  expect(renderTree(moduleMapNodes, { under: "ts/module-map", depth: 1 })).toBe(
    "- ts/\n  - module-map/\n    - tree.ts — ~ The tree\n    - render.ts — ?\n",
  );
  expect(renderTree(moduleMapNodes, { depth: 1 })).toBe("- README.md — How to install and use repo-map\n- ts/\n");
});

test("reproduces repo-map's repository index with its root line byte for byte", () => {
  const indexNodes: TreeNode[] = [
    { path: "root", label: "(repository root)", descriptor: "The root." },
    { path: "root/README.md", descriptor: "Readme." },
    { path: "root/app", label: "app/", descriptor: "! The app." },
    { path: "root/app/main.ts", descriptor: "?" },
    { path: "root/lib", label: "lib/", descriptor: "?" },
  ];
  expect(renderTree(indexNodes)).toBe(
    "- (repository root) — The root.\n  - README.md — Readme.\n  - app/ — ! The app.\n    - main.ts — ?\n  - lib/ — ?\n",
  );
});
