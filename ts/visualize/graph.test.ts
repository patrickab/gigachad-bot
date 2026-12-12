/** Tests of the viewer's document builder: ids, states, summaries, edges, sort order and the read of a real repository. */
import { afterEach, expect, test } from "bun:test";
import { basename } from "node:path";
import type { FileView, Overview, RepositorySnapshot } from "../index.ts";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { graphOf, readMapGraph } from "./graph.ts";

afterEach(cleanUpTestWorld);

function fileView(path: string, imports: string[] = [], importedBy: string[] = []): FileView {
  return { path, status: { state: "unexplored" }, summary: null, note: null, imports, importedBy };
}

function overview(text: string, stale: Overview["stale"] = []): Overview {
  return { text, version: "v1", author: { role: "coder", id: "c-1" }, time: "2024-01-01T00:00:00.000Z", stale };
}

/** Files at the root, in a folder and in a nested folder; directories without, with a current and with a stale overview. */
const snapshot: RepositorySnapshot = {
  files: [
    { ...fileView("README.md"), summary: "Readme.", status: { state: "current" } },
    fileView("src/a.ts", ["src/lib/b.ts", "src/lib/c.ts"]),
    fileView("src/lib/b.ts", [], ["src/a.ts", "src/lib/c.ts"]),
    fileView("src/lib/c.ts", ["src/lib/b.ts"], ["src/a.ts"]),
  ],
  directories: [
    { path: "", overview: null },
    { path: "src", overview: overview("About src.\nMore lines.") },
    { path: "src/lib", overview: overview("About lib.", [{ kind: "file_added", path: "src/lib/c.ts" }]) },
  ],
};

test("graphOf gives one node per file and per directory with the contract's ids, states and summaries", () => {
  const graph = graphOf(snapshot, "repo");

  const nodes = graph.nodes.map(({ id, kind, path, state, summary }) => ({ id, kind, path, state, summary }));
  expect(graph.repository).toBe("repo");
  expect(nodes).toEqual([
    { id: "/", kind: "directory", path: "", state: "unexplored", summary: null },
    { id: "README.md", kind: "file", path: "README.md", state: "current", summary: "Readme." },
    { id: "src/", kind: "directory", path: "src", state: "current", summary: "About src." },
    { id: "src/a.ts", kind: "file", path: "src/a.ts", state: "unexplored", summary: null },
    { id: "src/lib/", kind: "directory", path: "src/lib", state: "stale", summary: "About lib." },
    { id: "src/lib/b.ts", kind: "file", path: "src/lib/b.ts", state: "unexplored", summary: null },
    { id: "src/lib/c.ts", kind: "file", path: "src/lib/c.ts", state: "unexplored", summary: null },
  ]);
  const libNode = graph.nodes.find((node) => node.id === "src/lib/");
  expect(libNode?.kind === "directory" && libNode.directory).toEqual(snapshot.directories[2]);
});

test("graphOf links every node but the root to its parent and draws one imports edge per import, sorted", () => {
  const graph = graphOf(snapshot, "repo");

  expect(graph.edges).toEqual([
    { kind: "contains", source: "/", target: "README.md" },
    { kind: "contains", source: "/", target: "src/" },
    { kind: "contains", source: "src/", target: "src/a.ts" },
    { kind: "contains", source: "src/", target: "src/lib/" },
    { kind: "contains", source: "src/lib/", target: "src/lib/b.ts" },
    { kind: "contains", source: "src/lib/", target: "src/lib/c.ts" },
    { kind: "imports", source: "src/a.ts", target: "src/lib/b.ts" },
    { kind: "imports", source: "src/a.ts", target: "src/lib/c.ts" },
    { kind: "imports", source: "src/lib/c.ts", target: "src/lib/b.ts" },
  ]);
});

test("graphOf gives the same JSON text for the same snapshot, whatever the input order", () => {
  const reordered: RepositorySnapshot = { files: [...snapshot.files].reverse(), directories: [...snapshot.directories].reverse() };

  expect(JSON.stringify(graphOf(reordered, "repo"))).toBe(JSON.stringify(graphOf(snapshot, "repo")));
});

test("readMapGraph names the repository and holds its files", async () => {
  const repositoryDir = createRepository();
  writeRepositoryFile(repositoryDir, "README.md", "# Readme\n");
  writeRepositoryFile(repositoryDir, "src/a.ts", 'import { b } from "./b";\n');
  writeRepositoryFile(repositoryDir, "src/b.ts", "export const b = 1;\n");
  commitAll(repositoryDir, "initial");

  const graph = await readMapGraph(repositoryDir, { store: "repo", root: createTemporaryDirectory() });

  expect(graph.repository).toBe(basename(repositoryDir));
  expect(graph.nodes.map((node) => node.id)).toEqual(["/", "README.md", "src/", "src/a.ts", "src/b.ts"]);
  expect(graph.edges).toContainEqual({ kind: "imports", source: "src/a.ts", target: "src/b.ts" });
});
