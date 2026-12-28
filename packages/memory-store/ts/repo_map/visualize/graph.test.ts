/** Tests of the viewer's graph, node pages and search index, from given snapshots and from real repositories. */
import { afterEach, expect, test } from "bun:test";
import { readMapViews, resolveStore, type FileInterface, type FileNote, type FileView, type Overview, type RepositorySnapshot } from "../index.ts";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { appendOverview } from "../pages/overviews.ts";
import { createRepositoryReader, graphOf, searchIndexOf, viewRequestOf } from "./graph.ts";

afterEach(cleanUpTestWorld);

function fileView(path: string, imports: string[] = [], importedBy: string[] = []): FileView {
  return { path, status: { state: "unexplored" }, summary: null, note: null, imports, importedBy };
}

function overview(text: string, stale: Overview["stale"] = []): Overview {
  const parts = { summary: null, description: text, boundaries: [], whereToChange: [] };
  return { text, parts, version: "v1", author: { role: "coder", id: "c-1" }, time: "2024-01-01T00:00:00.000Z", stale };
}

const snapshot: RepositorySnapshot = {
  files: [
    { ...fileView("README.md"), summary: "Readme.", status: { state: "current" } },
    fileView("src/a.ts", ["src/lib/b.ts", "src/lib/c.ts"]),
    fileView("src/lib/b.ts", [], ["src/a.ts", "src/lib/c.ts"]),
    fileView("src/lib/c.ts", ["src/lib/b.ts"], ["src/a.ts"]),
  ],
  directories: [
    { path: "", overview: null },
    { path: "src", overview: overview("About src.\n\nMore lines.") },
    { path: "src/lib", overview: overview("About lib.", [{ kind: "file_added", path: "src/lib/c.ts" }]) },
  ],
  interfaces: [],
  diagnostics: { parseErrorFiles: [] },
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

test("graphOf gives a file node the size it is handed, and none without one", () => {
  const graph = graphOf(snapshot, "repo", new Map([["src/a.ts", 123]]));
  const bytesOf = (id: string) => graph.nodes.find((node) => node.id === id && node.kind === "file");
  expect(bytesOf("src/a.ts")).toMatchObject({ bytes: 123 });
  expect(bytesOf("README.md")).not.toHaveProperty("bytes");
});

test("graphOf carries the number of the snapshot's parse error files", () => {
  expect(graphOf(snapshot, "repo").parseErrorFileCount).toBe(0);
  const damaged: RepositorySnapshot = { ...snapshot, diagnostics: { parseErrorFiles: ["src/a.ts", "src/lib/b.ts"] } };
  expect(graphOf(damaged, "repo").parseErrorFileCount).toBe(2);
});

test("graphOf gives the same JSON text for the same snapshot, whatever the input order", () => {
  const reordered: RepositorySnapshot = { files: [...snapshot.files].reverse(), directories: [...snapshot.directories].reverse(), interfaces: [], diagnostics: { parseErrorFiles: [] } };

  expect(JSON.stringify(graphOf(reordered, "repo"))).toBe(JSON.stringify(graphOf(snapshot, "repo")));
});

const NOTE: FileNote = {
  summary: "The b constants.",
  description: "Holds b.",
  consumes: ["nothing"],
  provides: ["the constant b"],
  invariants: ["b stays 1"],
  state: ["none kept"],
  facts: ["a fact"],
  entry: "Library entry",
  version: "v1",
  author: { role: "coder", id: "c-1" },
  time: "2024-01-01T00:00:00.000Z",
};

function interfaceRow(path: string, name: string, description: string): FileInterface {
  const row = { path, name, kind: "constant", line: 1, endLine: 1, description, documentation: description, signature: "" } as const;
  return { ...row, importedBy: [], useCount: 0, useCountByImporter: {} };
}

test("searchIndexOf gives one entry per graph node with the note, list lines and interfaces of a file and the overview of a directory", () => {
  const notedSnapshot: RepositorySnapshot = {
    ...snapshot,
    files: snapshot.files.map((file) => (file.path === "src/lib/b.ts" ? { ...file, summary: NOTE.summary, note: NOTE } : file)),
    interfaces: [interfaceRow("src/lib/b.ts", "b", "The b value."), interfaceRow("src/lib/c.ts", "c", "")],
  };

  const index = searchIndexOf(notedSnapshot, "repo");

  expect(index.repository).toBe("repo");
  expect(index.entries).toEqual([
    { id: "/", summary: null, text: "" },
    { id: "README.md", summary: "Readme.", text: "" },
    { id: "src/", summary: "About src.", text: "More lines." },
    { id: "src/a.ts", summary: null, text: "" },
    { id: "src/lib/", summary: "About lib.", text: "" },
    {
      id: "src/lib/b.ts",
      summary: "The b constants.",
      text: ["Holds b.", "Library entry", "nothing", "the constant b", "b stays 1", "none kept", "a fact", "b", "The b value."].join("\n"),
    },
    { id: "src/lib/c.ts", summary: null, text: "c" },
  ]);
  expect(index.entries.map((entry) => entry.id)).toEqual(graphOf(notedSnapshot, "repo").nodes.map((node) => node.id));
});

test("graphOf gives another document when only a note's text changes", () => {
  const withNote = (note: FileNote): RepositorySnapshot => ({ ...snapshot, files: [{ ...snapshot.files[0]!, note }] });

  expect(graphOf(withNote(NOTE), "repo").viewsHash).not.toBe(graphOf(withNote({ ...NOTE, description: "Holds c." }), "repo").viewsHash);
});

test("viewRequestOf asks for the full view of a file, a directory and the root by node id", () => {
  expect(viewRequestOf("src/a.ts")).toEqual({ files: ["src/a.ts"], detail: "full" });
  expect(viewRequestOf("src/lib/")).toEqual({ directories: ["src/lib"], detail: "full" });
  expect(viewRequestOf("/")).toEqual({ directories: [""], detail: "full" });
});

function createCommittedRepository(): string {
  const repositoryDir = createRepository();
  writeRepositoryFile(repositoryDir, "README.md", "# Readme\n");
  writeRepositoryFile(repositoryDir, "src/a.ts", 'import { b } from "./b";\n');
  writeRepositoryFile(repositoryDir, "src/b.ts", "export const b = 1;\n");
  commitAll(repositoryDir, "initial");
  return repositoryDir;
}

test("the reader's graph names the repository by its store and holds its files", async () => {
  const repositoryDir = createCommittedRepository();
  const root = createTemporaryDirectory();
  await resolveStore(repositoryDir, { store: "repo", root });

  const graph = (await createRepositoryReader(root).graph("repo")).graph!;

  expect(graph.repository).toBe("repo");
  expect(graph.nodes.map((node) => node.id)).toEqual(["/", "README.md", "src/", "src/a.ts", "src/b.ts"]);
  expect(graph.edges).toContainEqual({ kind: "imports", source: "src/a.ts", target: "src/b.ts" });
  expect(graph.nodes.find((node) => node.id === "src/b.ts")).toMatchObject({ bytes: "export const b = 1;\n".length });
});

test("a directory with a free-prose overview has the summary of the map views, and its page and search text hold the whole text", async () => {
  const repositoryDir = createCommittedRepository();
  const store = await resolveStore(repositoryDir, { store: "repo", root: createTemporaryDirectory() });
  const prose = `The source of the app,\nwhich ${"does a great many things ".repeat(20)}until the last word.\n\nA second paragraph.`;
  await appendOverview(store, { directory: "src", base: null, author: { role: "coder", id: "c-1" }, text: prose, baseline: { files: {}, children: {} } });

  const reader = createRepositoryReader(store.root);
  const graph = (await reader.graph("repo")).graph!;
  const [view] = await readMapViews(repositoryDir, { directories: ["src"], detail: "summary" }, store);
  const page = await reader.page("repo", "src/");
  const searchIndex = await reader.searchIndex("repo");

  const { summary } = graph.nodes.find((node) => node.id === "src/")!;
  expect(summary).toStartWith("The source of the app, which does");
  expect(view).toMatchObject({ summary });
  expect(page).toMatchObject({ summary, full: { overview: { text: prose } } });
  expect(searchIndex.entries.find((entry) => entry.id === "src/")).toEqual({ id: "src/", summary, text: prose });
});
