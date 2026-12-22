/** Tests of the sidebar's pure logic: the tree model's nesting and order, the visible rows and a selection's ancestors. */
import { describe, expect, test } from "bun:test";
import { ancestorIds } from "../client-lib.ts";
import { buildTree, type TreeEntry, visibleRows } from "./sidebar-lib.ts";
import { directoryNode, fileNode, withNodes } from "./test-fixtures.ts";

const graph = withNodes([
  directoryNode(""),
  fileNode("Z.ts"),
  fileNode("a.ts"),
  directoryNode("src"),
  fileNode("src/b.ts"),
  directoryNode("src/a"),
  fileNode("src/a/c.ts"),
  directoryNode("docs"),
  directoryNode("Lib"),
]);

function childNames(entry: TreeEntry): string[] {
  return entry.children.map((child) => child.name);
}

describe("buildTree", () => {
  test("nests by path, directories before files, each in code-unit order", () => {
    const root = buildTree(graph);
    expect(root.name).toBe("repo");
    expect(childNames(root)).toEqual(["Lib", "docs", "src", "Z.ts", "a.ts"]);
    const source = root.children.find((child) => child.name === "src") as TreeEntry;
    expect(childNames(source)).toEqual(["a", "b.ts"]);
    expect(source.children[0]?.children.map((child) => child.node.id)).toEqual(["src/a/c.ts"]);
  });

  test("throws for a node whose parent directory is no node", () => {
    expect(() => buildTree(withNodes([directoryNode(""), fileNode("missing/a.ts")]))).toThrow("missing/");
  });
});

describe("visibleRows", () => {
  const root = buildTree(graph);
  const rowsFor = (openIds: readonly string[]): string[] =>
    visibleRows(root, new Set(openIds)).map((row) => `${row.depth}:${row.entry.node.id}`);

  test.each([
    { open: [], rows: ["0:/"] },
    { open: ["/"], rows: ["0:/", "1:Lib/", "1:docs/", "1:src/", "1:Z.ts", "1:a.ts"] },
    { open: ["/", "src/", "src/a/"], rows: ["0:/", "1:Lib/", "1:docs/", "1:src/", "2:src/a/", "3:src/a/c.ts", "2:src/b.ts", "1:Z.ts", "1:a.ts"] },
    { open: ["src/a/"], rows: ["0:/"] },
  ])("open $open", ({ open, rows }) => {
    expect(rowsFor(open)).toEqual([...rows]);
  });
});

describe("ancestorIds", () => {
  test.each([
    { id: "src/a/c.ts", ancestors: ["/", "src/", "src/a/"] },
    { id: "src/a/", ancestors: ["/", "src/"] },
    { id: "a.ts", ancestors: ["/"] },
    { id: "/", ancestors: [] },
  ])("$id", ({ id, ancestors }) => {
    expect(ancestorIds(id)).toEqual([...ancestors]);
  });
});
