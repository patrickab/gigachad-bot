/** Tests of the wiki panel's pure logic: the page HTML shows every section, escapes every string, renders markdown only through the renderer and links exactly the paths the graph holds. */
import { expect, test } from "bun:test";
import type { DirectoryMapView, FileInterface, FileMapView, FileNote, Overview } from "../../index.ts";
import type { MapNode } from "../types.ts";
import { directoryNode, fileNode, note } from "./test-fixtures.ts";
import { type PageContext, pageHtml, pendingPageHtml } from "./wiki-lib.ts";

/** Records what it is given and answers a marker that holds no text of its input. */
function fakeMarkdownRenderer(): { render: (markdown: string) => string; inputs: string[] } {
  const inputs: string[] = [];
  const render = (markdown: string): string => {
    inputs.push(markdown);
    return `<div class="rendered">rendered-${inputs.length}</div>`;
  };
  return { render, inputs };
}

function contextOf(nodes: readonly MapNode[], renderMarkdown: (markdown: string) => string): PageContext {
  const nodesById = new Map(nodes.map((node) => [node.id, node]));
  return { renderMarkdown, nodeById: (id) => nodesById.get(id) };
}

/** A context whose graph holds a node for every id. */
function everyNodeContext(renderMarkdown: (markdown: string) => string): PageContext {
  return { renderMarkdown, nodeById: (id) => fileNode(id) };
}

/** The markup of the tables below as escapeHtml gives it. */
function escapedItalics(markup: string): string {
  return markup.replaceAll("<i>", "&lt;i&gt;").replaceAll("</i>", "&lt;/i&gt;");
}

function linkedIds(html: string): string[] {
  return [...html.matchAll(/data-id="([^"]*)"/g)].map((match) => match[1] ?? "");
}

function interfaceRow(overrides: Partial<FileInterface>): FileInterface {
  return {
    path: "a.ts",
    name: "run",
    kind: "function",
    line: 3,
    endLine: 9,
    description: "",
    documentation: "",
    signature: "",
    importedBy: [],
    useCount: 0,
    useCountByImporter: {},
    ...overrides,
  };
}

/** Single-line strings of a file's page, each holding markup the HTML may carry only escaped. */
const FILE_MARKUP = {
  path: "<i>dir</i>/<i>file</i>",
  summary: "<i>summary</i>",
  entry: "<i>entry</i>",
  consumes: "<i>consumes</i>",
  provides: "<i>provides</i>",
  invariants: "<i>invariants</i>",
  state: "<i>state</i>",
  facts: "<i>facts</i>",
  role: "<i>role</i>",
  authorId: "<i>author-id</i>",
  time: "<i>time</i>",
  changedImport: "<i>changed-import</i>",
  import: "<i>import</i>",
  importedBy: "<i>imported-by</i>",
  interfaceName: "<i>interface-name</i>",
  signature: "<i>signature</i>",
  interfaceDescription: "<i>interface-description</i>",
  importer: "<i>importer</i>",
};

test("pageHtml of a file shows every section, escapes every single-line string and renders the description only through the renderer", () => {
  const description = "<script>description</script>\nsecond line";
  const fileNote: FileNote = {
    ...note,
    summary: FILE_MARKUP.summary,
    description,
    entry: FILE_MARKUP.entry,
    consumes: [FILE_MARKUP.consumes],
    provides: [FILE_MARKUP.provides],
    invariants: [FILE_MARKUP.invariants],
    state: [FILE_MARKUP.state],
    facts: [FILE_MARKUP.facts],
    author: { role: FILE_MARKUP.role, id: FILE_MARKUP.authorId },
    time: FILE_MARKUP.time,
  };
  const status = { state: "check" as const, changedImports: [FILE_MARKUP.changedImport] };
  const row = interfaceRow({
    path: FILE_MARKUP.path,
    name: FILE_MARKUP.interfaceName,
    signature: FILE_MARKUP.signature,
    description: FILE_MARKUP.interfaceDescription,
    importedBy: [FILE_MARKUP.importer],
    useCount: 4,
    useCountByImporter: { [FILE_MARKUP.importer]: 4 },
  });
  const page: FileMapView = {
    kind: "file",
    path: FILE_MARKUP.path,
    status,
    summary: FILE_MARKUP.summary,
    entry: FILE_MARKUP.entry,
    description,
    full: {
      path: FILE_MARKUP.path,
      status,
      summary: FILE_MARKUP.summary,
      note: fileNote,
      imports: [FILE_MARKUP.import],
      importedBy: [FILE_MARKUP.importedBy],
      contentHash: "hash",
    },
    interfaces: [row],
  };
  const renderer = fakeMarkdownRenderer();

  const html = pageHtml(page, everyNodeContext(renderer.render));

  expect(html).not.toContain("<i>");
  for (const markup of Object.values(FILE_MARKUP)) expect(html).toContain(escapedItalics(markup));
  for (const heading of ["Note", "Consumes", "Provides", "Invariants", "State", "Facts", "Imports", "Imported by", "Interfaces"]) {
    expect(html).toContain(`>${heading}`);
  }
  expect(html).toContain("function");
  expect(html).toContain(":3–9");
  expect(renderer.inputs).toEqual([description]);
  expect(html).toContain('<div class="rendered">rendered-1</div>');
  expect(html).not.toContain("description</script>");
  expect(html).not.toContain("description&lt;/script&gt;");
});

test("pageHtml of a file without note shows its header comment's line, and of an unexplored file that it has neither", () => {
  const full = { path: "a.ts", status: { state: "current" as const }, summary: "Header line.", note: null, imports: [], importedBy: [], contentHash: null };
  const withHeader: FileMapView = { kind: "file", path: "a.ts", status: full.status, summary: full.summary, full, interfaces: [] };
  const unexploredFull = { ...full, status: { state: "unexplored" as const }, summary: null };
  const unexplored: FileMapView = { ...withHeader, status: unexploredFull.status, summary: null, full: unexploredFull };
  const context = everyNodeContext(fakeMarkdownRenderer().render);

  expect(pageHtml(withHeader, context)).toContain("Header line.");
  expect(pageHtml(unexplored, context)).toContain("no note and no header comment");
});

const DIRECTORY_MARKUP = {
  path: "<i>dir</i>",
  role: "<i>role</i>",
  authorId: "<i>author-id</i>",
  time: "<i>time</i>",
  staleFile: "<i>stale-file</i>",
  staleChild: "<i>stale-child</i>",
  subdirectory: "<i>sub</i>",
  subdirectorySummary: "<i>sub-summary</i>",
  file: "<i>file</i>",
  fileSummary: "<i>file-summary</i>",
  entry: "<i>entry</i>",
  importsFrom: "<i>imports-from</i>",
  importedBy: "<i>imported-by</i>",
  interfaceName: "<i>interface-name</i>",
};

test("pageHtml of a directory shows every section, escapes every single-line string and renders the overview only through the renderer", () => {
  const text = "<script>overview</script>\n\n- point";
  const directory = DIRECTORY_MARKUP.path;
  const filePath = `${directory}/${DIRECTORY_MARKUP.file}`;
  const overview: Overview = {
    text,
    parts: { summary: null, description: text, boundaries: [], whereToChange: [] },
    version: "v1",
    author: { role: DIRECTORY_MARKUP.role, id: DIRECTORY_MARKUP.authorId },
    time: DIRECTORY_MARKUP.time,
    stale: [
      { kind: "file_added", path: `${directory}/${DIRECTORY_MARKUP.staleFile}` },
      { kind: "child_removed", path: `${directory}/${DIRECTORY_MARKUP.staleChild}` },
    ],
  };
  const page: DirectoryMapView = {
    kind: "directory",
    path: directory,
    state: "stale",
    summary: null,
    description: text,
    full: {
      overview,
      subdirectories: [{ path: `${directory}/${DIRECTORY_MARKUP.subdirectory}`, state: "current", summary: DIRECTORY_MARKUP.subdirectorySummary }],
      files: [{ path: filePath, status: { state: "current" }, summary: DIRECTORY_MARKUP.fileSummary, entry: DIRECTORY_MARKUP.entry }],
      entryPoints: [filePath],
      importsFrom: [DIRECTORY_MARKUP.importsFrom],
      importedBy: [DIRECTORY_MARKUP.importedBy],
    },
    interfaces: [interfaceRow({ path: filePath, name: DIRECTORY_MARKUP.interfaceName })],
  };
  const renderer = fakeMarkdownRenderer();

  const html = pageHtml(page, everyNodeContext(renderer.render));

  expect(html).not.toContain("<i>");
  for (const markup of Object.values(DIRECTORY_MARKUP)) expect(html).toContain(escapedItalics(markup));
  for (const heading of ["Overview", "Directories", "Files", "Entry points", "Imports from", "Imported by", "Interfaces"]) {
    expect(html).toContain(`>${heading}`);
  }
  expect(html).toContain("file added");
  expect(html).toContain("child removed");
  expect(renderer.inputs).toEqual([text]);
  expect(html).toContain('<div class="rendered">rendered-1</div>');
  expect(html).not.toContain("overview</script>");
});

test("a path becomes a link exactly when the graph holds its node, directory ids with their slash and the root", () => {
  const graphNodes = [directoryNode(""), directoryNode("src"), directoryNode("lib"), fileNode("src/a.ts"), fileNode("src/b.ts")];
  const markdown = "<p><code>src/b.ts</code>, <code>b.ts</code>, <code>lib</code>, <code>gone.ts</code></p><pre><code>src/b.ts</code></pre>";
  const context = contextOf(graphNodes, () => markdown);
  const overview: Overview = {
    text: "markdown",
    parts: { summary: null, description: "markdown", boundaries: [], whereToChange: [] },
    version: "v1",
    author: { role: "coder", id: "c" },
    time: "t",
    stale: [
      { kind: "file_removed", path: "src/gone.ts" },
      { kind: "child_added", path: "src/lib" },
    ],
  };
  const page: DirectoryMapView = {
    kind: "directory",
    path: "src",
    state: "stale",
    summary: null,
    full: {
      overview,
      subdirectories: [],
      files: [{ path: "src/a.ts", status: { state: "current" }, summary: null }],
      entryPoints: [],
      importsFrom: ["lib", "missing"],
      importedBy: [""],
    },
    interfaces: [interfaceRow({ path: "src/a.ts", importedBy: ["src/b.ts", "outside.ts"], useCount: 2, useCountByImporter: { "src/b.ts": 1, "outside.ts": 1 } })],
  };

  const ids = linkedIds(pageHtml(page, context));

  expect(new Set(ids)).toEqual(new Set(["/", "src/a.ts", "src/b.ts", "lib/"]));
  expect(ids.filter((id) => id === "src/b.ts")).toHaveLength(3);
});

test("state markers show for stale, check and unexplored entries, not for current ones", () => {
  const states = ["stale", "check", "unexplored", "current"] as const;
  const page: DirectoryMapView = {
    kind: "directory",
    path: "",
    state: "unexplored",
    summary: null,
    full: {
      overview: null,
      subdirectories: [],
      files: states.map((state) => ({ path: `${state}.ts`, status: state === "check" ? { state, changedImports: ["x.ts"] } : { state }, summary: null })),
      entryPoints: [],
      importsFrom: [],
      importedBy: [],
    },
    interfaces: [],
  };

  const html = pageHtml(page, everyNodeContext(fakeMarkdownRenderer().render));

  for (const state of ["stale", "check", "unexplored"]) expect(html).toContain(`state-dot state-${state}`);
  expect(html).not.toContain("state-dot state-current");
});

test("pendingPageHtml shows the graph node's path and state with the load's failure message escaped", () => {
  const node = fileNode("src/a.ts");

  const html = pendingPageHtml(node, { kind: "failed", message: "<b>gone</b>" }, everyNodeContext(fakeMarkdownRenderer().render));

  expect(html).toContain("src/a.ts");
  expect(html).toContain("Unexplored");
  expect(html).toContain("&lt;b&gt;gone&lt;/b&gt;");
});
