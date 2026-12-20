/** Tests of the viewer page's pure logic: the filter, the topology signature, the state colours, the reader's escaping and the start page. */
import { expect, test } from "bun:test";
import type { FileNote, FileState, KnownRepository, Overview } from "../index.ts";
import {
  descendantFileCounts,
  nodeRadius,
  parentIdOf,
  STATE_COLORS,
  escapeHtml,
  matchesFilter,
  readerHtml,
  repositoryEntryHtml,
  repositoryFragment,
  repositoryOfFragment,
  parseErrorNotice,
  summarizeGraph,
  topologySignature,
} from "./client-lib.ts";
import type { DirectoryNode, FileNode, MapEdge, MapGraph, MapNode } from "./types.ts";

const ALL_STATES = new Set<FileState>(["unexplored", "stale", "check", "current"]);

test.each([
  ["empty query keeps every chosen state", { path: "src/a.ts", summary: null }, "", ALL_STATES, true],
  ["query in the path, other case", { path: "src/Parser.ts", summary: null }, "pARSER", ALL_STATES, true],
  ["query in the summary, other case", { path: "src/a.ts", summary: "Reads the CONFIG." }, "config", ALL_STATES, true],
  ["query in neither", { path: "src/a.ts", summary: "Reads the config." }, "writer", ALL_STATES, false],
  ["no summary and query not in the path", { path: "src/a.ts", summary: null }, "config", ALL_STATES, false],
  ["state not chosen", { path: "src/a.ts", summary: null }, "", new Set<FileState>(["stale"]), false],
  ["query matches but state not chosen", { path: "src/a.ts", summary: null }, "a.ts", new Set<FileState>(["stale"]), false],
] as const)("matchesFilter: %s", (_case, node, query, states, isKept) => {
  expect(matchesFilter({ ...node, state: "current" }, { query, states })).toBe(isKept);
});

test("STATE_COLORS gives the four states four distinct colours", () => {
  expect(new Set(Object.values(STATE_COLORS)).size).toBe(4);
});

function fileNode(path: string, overrides: Partial<FileNode> = {}): FileNode {
  const file = { path, status: { state: "unexplored" as const }, summary: null, note: null, imports: [], importedBy: [] };
  return { id: path, path, state: "unexplored", summary: null, kind: "file", file, ...overrides };
}

function directoryNode(path: string, overview: Overview | null = null): DirectoryNode {
  const id = path === "" ? "/" : `${path}/`;
  return { id, path, state: overview === null ? "unexplored" : "current", summary: null, kind: "directory", directory: { path, overview } };
}

const baseGraph: MapGraph = {
  repository: "repo",
  nodes: [directoryNode(""), fileNode("a.ts"), fileNode("b.ts")],
  edges: [
    { kind: "contains", source: "/", target: "a.ts" },
    { kind: "contains", source: "/", target: "b.ts" },
    { kind: "imports", source: "a.ts", target: "b.ts" },
  ],
  parseErrorFileCount: 0,
};

function withNodes(nodes: MapNode[]): MapGraph {
  return { ...baseGraph, nodes };
}

function withEdges(edges: MapEdge[]): MapGraph {
  return { ...baseGraph, edges };
}

const note: FileNote = {
  summary: "A.",
  description: "Does A.",
  consumes: ["x"],
  provides: [],
  invariants: [],
  state: [],
  facts: [],
  version: "v1",
  author: { role: "coder", id: "c-1" },
  time: "2024-01-01T00:00:00.000Z",
};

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

/** Records what it is given and answers a marker that holds no text of its input. */
function fakeMarkdownRenderer(): { render: (markdown: string) => string; inputs: string[] } {
  const inputs: string[] = [];
  const render = (markdown: string): string => {
    inputs.push(markdown);
    return `<div class="rendered">rendered-${inputs.length}</div>`;
  };
  return { render, inputs };
}

const hasEveryNode = (): boolean => true;

/** The markup of the tables below as escapeHtml gives it. */
function escapedItalics(markup: string): string {
  return markup.replaceAll("<i>", "&lt;i&gt;").replaceAll("</i>", "&lt;/i&gt;");
}

/** Single-line strings of the reader, each holding markup the HTML may carry only escaped. */
const FILE_MARKUP = {
  path: "<i>path</i>",
  summary: "<i>summary</i>",
  listLine: "<i>list-line</i>",
  role: "<i>role</i>",
  authorId: "<i>author-id</i>",
  time: "<i>time</i>",
  changedImport: "<i>changed-import</i>",
  import: "<i>import</i>",
  importedBy: "<i>imported-by</i>",
};

test("readerHtml of a file escapes every single-line string and renders the description only through the renderer", () => {
  const description = "<script>description</script>\nsecond line";
  const fileNote: FileNote = {
    ...note,
    summary: FILE_MARKUP.summary,
    description,
    consumes: [FILE_MARKUP.listLine],
    provides: [FILE_MARKUP.listLine],
    invariants: [FILE_MARKUP.listLine],
    state: [FILE_MARKUP.listLine],
    facts: [FILE_MARKUP.listLine],
    author: { role: FILE_MARKUP.role, id: FILE_MARKUP.authorId },
    time: FILE_MARKUP.time,
  };
  const file = {
    path: FILE_MARKUP.path,
    status: { state: "check" as const, changedImports: [FILE_MARKUP.changedImport] },
    summary: FILE_MARKUP.summary,
    note: fileNote,
    imports: [FILE_MARKUP.import],
    importedBy: [FILE_MARKUP.importedBy],
  };
  const node: FileNode = { id: file.path, path: file.path, state: "check", summary: file.summary, kind: "file", file };
  const renderer = fakeMarkdownRenderer();

  const html = readerHtml(node, renderer.render, hasEveryNode);

  expect(html).not.toContain("<i>");
  for (const markup of Object.values(FILE_MARKUP)) expect(html).toContain(escapedItalics(markup));
  expect(renderer.inputs).toEqual([description]);
  expect(html).toContain('<div class="rendered">rendered-1</div>');
  expect(html).not.toContain("description</script>");
  expect(html).not.toContain("description&lt;/script&gt;");
});

const DIRECTORY_MARKUP = {
  path: "<i>dir</i>",
  role: "<i>role</i>",
  authorId: "<i>author-id</i>",
  time: "<i>time</i>",
  staleFile: "<i>dir</i>/<i>stale-file</i>",
  staleChild: "<i>dir</i>/<i>stale-child</i>",
};

test("readerHtml of a directory escapes every single-line string and renders the overview only through the renderer", () => {
  const text = "<script>overview</script>\n\n- point";
  const overview: Overview = {
    text,
    parts: { summary: null, description: text, boundaries: [], whereToChange: [] },
    version: "v1",
    author: { role: DIRECTORY_MARKUP.role, id: DIRECTORY_MARKUP.authorId },
    time: DIRECTORY_MARKUP.time,
    stale: [
      { kind: "file_added", path: DIRECTORY_MARKUP.staleFile },
      { kind: "child_removed", path: DIRECTORY_MARKUP.staleChild },
    ],
  };
  const node: DirectoryNode = { ...directoryNode(DIRECTORY_MARKUP.path, overview), state: "stale" };
  const renderer = fakeMarkdownRenderer();

  const html = readerHtml(node, renderer.render, (id) => id === DIRECTORY_MARKUP.staleFile);

  expect(html).not.toContain("<i>");
  for (const markup of Object.values(DIRECTORY_MARKUP)) expect(html).toContain(escapedItalics(markup));
  expect(renderer.inputs).toEqual([text]);
  expect(html).toContain('<div class="rendered">rendered-1</div>');
  expect(html).not.toContain("overview</script>");
  expect(html).not.toContain("overview&lt;/script&gt;");
});

test("summarizeGraph counts file nodes per state and takes the overview line from the root directory node", () => {
  const graph = withNodes([
    { ...directoryNode("", null), state: "stale", summary: "The root overview." },
    { ...directoryNode("src", null), state: "current" },
    fileNode("a.ts", { state: "stale" }),
    fileNode("b.ts", { state: "stale" }),
    fileNode("src/c.ts", { state: "unexplored" }),
  ]);

  expect(summarizeGraph(graph)).toEqual({
    overviewLine: "The root overview.",
    fileCountByState: { stale: 2, unexplored: 1, check: 0, current: 0 },
  });
});

test("summarizeGraph gives no overview line when the root directory has no overview", () => {
  expect(summarizeGraph(baseGraph).overviewLine).toBeNull();
});

test.each(["plain", "with space", "a/b", "hash#name", "100%", "..", "ünïcode"])(
  "repositoryOfFragment reverses repositoryFragment for %p",
  (name) => {
    expect(repositoryOfFragment(repositoryFragment(name))).toBe(name);
  },
);

test.each([
  ["no fragment, no repository to open", "", null, null],
  ["no fragment, the static copy's repository", "", "repo", "repo"],
  ["#/ is the start page", "#/", "repo", null],
  ["a fragment without the prefix is the start page", "#other", "repo", null],
  ["a fragment that does not decode stays as written", "#/%E0", null, "%E0"],
] as const)("repositoryOfFragment: %s", (_case, fragment, openRepository, shown) => {
  expect(repositoryOfFragment(fragment, openRepository)).toBe(shown);
});

const ENTRY_MARKUP = {
  name: "<i>name</i> #1",
  checkoutDir: "/home/<i>path</i>",
  overviewLine: "<i>overview</i>",
  message: "<i>failed</i>",
};

function knownRepository(isAvailable: boolean): KnownRepository {
  return { name: ENTRY_MARKUP.name, checkoutDir: ENTRY_MARKUP.checkoutDir, isAvailable };
}

const loadedSummary = {
  overviewLine: ENTRY_MARKUP.overviewLine,
  fileCountByState: { stale: 3, check: 0, unexplored: 7, current: 11 },
};

test.each([
  ["loaded", { status: "loaded", summary: loadedSummary }, ENTRY_MARKUP.overviewLine],
  ["failed", { status: "failed", message: ENTRY_MARKUP.message }, ENTRY_MARKUP.message],
] as const)("repositoryEntryHtml of an available repository, %s: escapes and links to its fragment", (_case, load, shownText) => {
  const html = repositoryEntryHtml(knownRepository(true), load);

  expect(html).not.toContain("<i>");
  expect(html).toContain(escapeHtml(ENTRY_MARKUP.name));
  expect(html).toContain(escapeHtml(shownText));
  expect(html).toContain(`href="${escapeHtml(repositoryFragment(ENTRY_MARKUP.name))}"`);
});

test("repositoryEntryHtml of a loaded repository shows the count of each state", () => {
  const html = repositoryEntryHtml(knownRepository(true), { status: "loaded", summary: loadedSummary });

  for (const [state, count] of Object.entries(loadedSummary.fileCountByState)) {
    expect(html).toContain(`state-${state}"><span class="swatch"></span>${count} ${state}<`);
  }
});

test("repositoryEntryHtml of a repository that is not available shows its last path and no link", () => {
  const html = repositoryEntryHtml(knownRepository(false), { status: "loaded", summary: loadedSummary });

  expect(html).not.toContain("<i>");
  expect(html).toContain(escapeHtml(ENTRY_MARKUP.name));
  expect(html).toContain(escapeHtml(ENTRY_MARKUP.checkoutDir));
  expect(html).not.toContain("href=");
  expect(html).not.toContain(escapeHtml(ENTRY_MARKUP.overviewLine));
});

test.each([
  { parseErrorFileCount: 0, notice: null },
  { parseErrorFileCount: 1, notice: "1 file parsed with errors" },
  { parseErrorFileCount: 3, notice: "3 files parsed with errors" },
])("parseErrorNotice of $parseErrorFileCount is $notice", ({ parseErrorFileCount, notice }) => {
  expect(parseErrorNotice(parseErrorFileCount)).toBe(notice);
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
