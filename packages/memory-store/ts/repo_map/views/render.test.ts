import { expect, test } from "bun:test";
import type { FileInterface, NoteRead } from "../notes/types.ts";
import type { Overview } from "../types.ts";
import type { FileUsage } from "../usage.ts";
import { renderFileUsages, renderMapViews, renderRepositoryIndex } from "./render.ts";
import type { DirectoryMapView, FileMapView, IndexFile, MapDetail, MapViewEntry, RepositoryIndex } from "./types.ts";

const index: RepositoryIndex = {
  directories: [
    { path: "", id: "e3b", state: "current", summary: "The root.", files: [{ path: "README.md", status: { state: "current" }, summary: "Readme." }] },
    { path: "app", id: "a17", state: "stale", summary: "The app.", files: [{ path: "app/main.ts", status: { state: "unexplored" }, summary: null }] },
    { path: "lib", id: "39e", state: "unexplored", summary: null, files: [] },
  ],
};

const noteRead: NoteRead = {
  path: "app/main.ts",
  status: { state: "current" },
  summary: "The app.",
  note: {
    summary: "The app.",
    entry: "Backend app",
    description: "Starts the server.",
    consumes: ["the database"],
    provides: ["the routes"],
    invariants: ["one server per port"],
    state: ["the open sockets"],
    facts: ["starts twice in tests"],
    version: "nv-1",
    author: { role: "coder", id: "c-1" },
    time: "2025-01-02T03:04:05.000Z",
  },
  imports: ["core/db.ts"],
  importedBy: ["lib/util.ts"],
  contentHash: "ab12cd34",
};

const staleOverview: Overview = {
  text: "The app.\n\nRuns the server.",
  parts: { summary: "The app.", description: "Runs the server.", boundaries: [], whereToChange: [] },
  version: "ov-7",
  author: { role: "coder", id: "c-1" },
  time: "2025-01-02T03:04:05.000Z",
  stale: [{ kind: "file_added", path: "app/new.ts" }],
};

function fileView(detail: MapDetail): FileMapView {
  const view: FileMapView = { kind: "file", path: "app/main.ts", directoryId: "a17", status: { state: "current" }, summary: "The app.", entry: "Backend app" };
  if (detail === "short") return view;
  return detail === "reduced" ? { ...view, note: noteRead.note } : { ...view, full: noteRead, interfaces: interfaceRows };
}

const ownFiles: IndexFile[] = [
  { path: "app/extra.ts", status: { state: "unexplored" }, summary: null },
  { path: "app/main.ts", status: { state: "stale" }, summary: "The app.", entry: "Backend app" },
];
const ownFileLines = ["- app/extra.ts — ?", "- app/main.ts — ! The app. (entry: Backend app)"];

function directoryView(detail: MapDetail): DirectoryMapView {
  const view: DirectoryMapView = { kind: "directory", path: "app", id: "a17", state: "stale", summary: "The app." };
  if (detail === "short") return { ...view, files: ownFiles };
  const parts = { ...staleOverview.parts, boundaries: ["Not the database."], whereToChange: [{ change: "Routes", paths: ["app/routes.ts"] }] };
  const overview: Overview = { ...staleOverview, parts };
  if (detail === "reduced") return { ...view, overview };
  const full = {
    overview,
    subdirectories: [{ path: "app/core", id: "0c1", state: "unexplored" as const, summary: null }],
    files: ownFiles,
    entryPoints: ["app/main.ts"],
    importsFrom: [{ path: "core", id: "d1e" }],
    importedBy: [{ path: "", id: "e3b" }],
  };
  return { ...view, full, testDirectories: [{ path: "app/test", id: "9f0" }], interfaces: interfaceRows };
}

test("a carried overview names its earlier path at reduced and full", () => {
  for (const detail of ["reduced", "full"] as const) {
    const view = directoryView(detail);
    const carried: Overview = { ...staleOverview, carriedFrom: "former" };
    const text = renderMapViews([detail === "full" ? { ...view, full: { ...view.full!, overview: carried } } : { ...view, overview: carried }]);
    expect(text).toContain("Carried from `former`");
    expect(renderMapViews([view])).not.toContain("Carried from");
  }
});

test("an index without files holds one line per directory", () => {
  const directoriesOnly = { directories: index.directories.map(({ files: _files, ...directory }) => directory) };
  expect(renderRepositoryIndex(directoriesOnly).trimEnd().split("\n")).toHaveLength(3);
});

test("the index renders as nested bullets under the root title, unexplored marked ? and stale !, a bare name where marker and summary are empty", () => {
  const nestedIndex: RepositoryIndex = {
    directories: [
      { path: "", id: "e3b", state: "current", summary: "The root.", files: [{ path: "README.md", status: { state: "current" }, summary: "Readme." }] },
      {
        path: "app",
        id: "a17",
        state: "stale",
        summary: "The app.",
        files: [{ path: "app/main.ts", status: { state: "unexplored" }, summary: null, entry: "Backend app" }],
      },
      {
        path: "app/core",
        id: "0c1",
        state: "current",
        summary: null,
        files: [
          { path: "app/core/util.ts", status: { state: "current" }, summary: null },
          { path: "app/core/cli.ts", status: { state: "current" }, summary: null, entry: "Command line" },
        ],
      },
      { path: "lib", id: "39e", state: "unexplored", summary: null, files: [] },
    ],
  };
  expect(renderRepositoryIndex(nestedIndex)).toBe(
    [
      "- (repository root) [e3b] — The root.",
      "  - README.md — Readme.",
      "  - app/ [a17] — ! The app.",
      "    - main.ts — ? (entry: Backend app)",
      "    - core/ [0c1]",
      "      - util.ts",
      "      - cli.ts (entry: Command line)",
      "  - lib/ [39e] — ?",
      "",
    ].join("\n"),
  );
});

test("a mixed list renders every entry in order and an unknown one as a single line naming its path", () => {
  const directory: DirectoryMapView = { kind: "directory", path: "lib", id: "39e", state: "unexplored", summary: null };
  const entries: MapViewEntry[] = [fileView("short"), { kind: "unknown", path: "nowhere/x.ts" }, directory];
  const text = renderMapViews(entries);
  const unknownLines = text.split("\n").filter((line) => line.includes("nowhere/x.ts"));
  expect(unknownLines).toHaveLength(1);
  expect(unknownLines[0]).toContain("unknown");
  const positions = ["app/main.ts", "nowhere/x.ts", "lib/"].map((part) => text.indexOf(part));
  expect(positions).toEqual([...positions].sort((left, right) => left - right));
  expect(positions[0]).toBeGreaterThanOrEqual(0);
});

const linesOf = (view: MapViewEntry): string[] => renderMapViews([view]).trimEnd().split("\n");

const NOTE_ITEMS = ["the database", "the routes", "one server per port", "the open sockets", "starts twice in tests"];

test("a short view is one line, for a directory followed by one per own file", () => {
  expect(linesOf(fileView("short"))).toEqual(["# app/main.ts [a17] — The app. (entry: Backend app)"]);
  expect(linesOf(directoryView("short"))).toEqual(["# app/ [a17] — ! The app.", ...ownFileLines]);
});

test("a reduced file view shows the state with its reason and every part of the note, no import and no interface", () => {
  const text = renderMapViews([fileView("reduced")]);
  expect(text).toStartWith("# app/main.ts [a17] — The app. (entry: Backend app)\nStatus: current — the note matches the file\n");
  for (const part of ["nv-1", "Starts the server.", ...NOTE_ITEMS]) expect(text).toContain(part);
  for (const absent of ["core/db.ts", "lib/util.ts", "ab12cd34", "Interfaces"]) expect(text).not.toContain(absent);
});

test("a full file view adds content hash, imports, importers and interfaces", () => {
  const text = renderMapViews([fileView("full")]);
  for (const part of ["nv-1", "Starts the server.", ...NOTE_ITEMS, "core/db.ts", "lib/util.ts", "ab12cd34", ...rowLines]) expect(text).toContain(part);
});

test("a reduced directory view shows the whole overview, no file, no import and no interface", () => {
  const text = renderMapViews([directoryView("reduced")]);
  for (const part of ["# app/ [a17] — ! The app.", "ov-7", "app/new.ts", "Runs the server.", "- Not the database.", "- Routes: `app/routes.ts`"]) {
    expect(text).toContain(part);
  }
  for (const absent of ["app/main.ts", "app/extra.ts", "core/", "Imports from", "Imported by", "Interfaces"]) expect(text).not.toContain(absent);
});

test("a full directory view adds subdirectories, files, test directories, entry points, imports and interfaces, each directory with its ID", () => {
  const lines = linesOf(directoryView("full"));
  const reducedLines = linesOf(directoryView("reduced"));
  expect(lines.slice(0, reducedLines.length)).toEqual(reducedLines);
  const added = ["- app/core/ [0c1] — ?", ...ownFileLines, "- app/test/ [9f0]", "- app/main.ts", "Imports from:", "- core/ [d1e]", "Imported by:", "- (repository root) [e3b]"];
  for (const line of [...added, ...rowLines]) expect(lines).toContain(line);
});

test("a missing or stale text is marked at every level", () => {
  for (const detail of ["short", "reduced", "full"] as const) {
    const staleFull = { ...noteRead, status: { state: "stale" } } as const;
    const missingFull = { ...noteRead, status: { state: "unexplored" }, summary: null, note: null } as const;
    const view = fileView(detail);
    const staleFile: FileMapView = { ...view, status: staleFull.status, ...(detail === "full" && { full: staleFull }) };
    const { entry: _entry, ...unwritten } = view;
    const missingFile: FileMapView = {
      ...unwritten,
      status: missingFull.status,
      summary: null,
      ...(detail === "reduced" && { note: null }),
      ...(detail === "full" && { full: missingFull }),
    };
    expect(linesOf(staleFile)[0]).toBe("# app/main.ts [a17] — ! The app. (entry: Backend app)");
    expect(linesOf(missingFile)[0]).toBe("# app/main.ts [a17] — ?");

    const directory = directoryView(detail);
    const missingDirectory: DirectoryMapView = {
      ...directory,
      state: "unexplored",
      summary: null,
      ...(detail === "reduced" && { overview: null }),
      ...(detail === "full" && { full: { ...directory.full!, overview: null } }),
    };
    expect(linesOf(directory)[0]).toBe("# app/ [a17] — ! The app.");
    expect(linesOf(missingDirectory)[0]).toBe("# app/ [a17] — ?");
    expect(linesOf(missingDirectory).includes("No overview.")).toBe(detail !== "short");
  }
});

test("a reduced directory view with some files set ends in their lines, in the form of the short view", () => {
  const [, secondFile] = ownFiles;
  const reduced = directoryView("reduced");
  const lines = linesOf({ ...reduced, files: [secondFile!] });
  expect(lines).toEqual([...linesOf(reduced), "", "Files:", ownFileLines[1]!]);
});

test("an overview without description leaves no empty line for it", () => {
  const overview: Overview = { ...staleOverview, stale: [], parts: { ...staleOverview.parts, description: "", boundaries: ["B"] } };
  const text = renderMapViews([{ ...directoryView("reduced"), overview }]);
  expect(text).not.toMatch(/\n\n\n/);
  expect(text.endsWith("\n\n")).toBe(false);
});

const interfaceRows: FileInterface[] = [
  { path: "lib/a.ts", name: "add", kind: "function", line: 12, endLine: 12, description: "Adds two numbers.", documentation: "Adds two numbers.", signature: "export function add(a: number,\n  b: number): number", importedBy: ["app/x.ts", "app/y.ts"], useCount: 12, useCountByImporter: { "app/x.ts": 5, "app/y.ts": 7 } },
  { path: "lib/b.ts", name: "Box", kind: "class", line: 3, endLine: 3, description: "", documentation: "", signature: "", importedBy: ["app/x.ts"], useCount: 1, useCountByImporter: { "app/x.ts": 1 } },
  { path: "lib/c.ts", name: "gone", kind: "unknown", line: null, endLine: null, description: "", documentation: "", signature: "", importedBy: ["app/x.ts"], useCount: 0, useCountByImporter: { "app/x.ts": 0 } },
];

const rowLines = [
  "lib/a.ts:12  add  function  export function add(a: number, b: number): number  Adds two numbers.",
  "lib/b.ts:3  Box  class",
  "lib/c.ts  gone  unknown",
];

test("a view with interfaces ends in one line per row, in order, the path alone for a null line", () => {
  const fileText = renderMapViews([fileView("full")]);
  const directory: DirectoryMapView = { kind: "directory", path: "lib", id: "39e", state: "unexplored", summary: null, interfaces: interfaceRows };
  const directoryText = renderMapViews([directory]);

  for (const text of [fileText, directoryText]) {
    const lines = text.trimEnd().split("\n");
    expect(lines.slice(-rowLines.length)).toEqual(rowLines);
  }
});

test("a row's location is <path>:<start>-<end> for a multi-line definition, <path>:<line> for one line, <path> without a line", () => {
  const rowsWithLines = (line: number | null, endLine: number | null) => interfaceRows.slice(0, 1).map((row) => ({ ...row, line, endLine }));
  const locationOf = (line: number | null, endLine: number | null) => {
    const directory: DirectoryMapView = { kind: "directory", path: "lib", id: "39e", state: "unexplored", summary: null, interfaces: rowsWithLines(line, endLine) };
    return renderMapViews([directory]).trimEnd().split("\n").at(-1)!.split(" ")[0];
  };
  expect(locationOf(12, 15)).toBe("lib/a.ts:12-15");
  expect(locationOf(12, 12)).toBe("lib/a.ts:12");
  expect(locationOf(null, null)).toBe("lib/a.ts");
});

/** The lines of the block of the single export `add` of `lib/a.ts`, without the lines about the whole answer. */
function exportBlock(usedBy: string[], handedOnBy: string[] = [], wholeFileImportedBy: string[] = []): string[] {
  const usage: FileUsage = {
    path: "lib/a.ts",
    importedBy: [],
    exports: [{ row: interfaceRows[0]!, usedBy, handedOnBy }],
    wholeFileImportedBy,
    tests: [],
    indirectTestCount: 0,
  };
  const lines = renderFileUsages([usage.path], new Map([[usage.path, usage]])).trimEnd().split("\n");
  return lines.slice(lines.indexOf("# lib/a.ts") + 1, lines.findIndex((line) => line.startsWith("Tests that load")));
}

test("a usage names an export's users, production and tests apart", () => {
  expect(exportBlock(["app/x.ts", "app/x.test.ts"])).toEqual(["add:12", "  production: app/x.ts", "  tests: app/x.test.ts"]);
});

test("a usage says of an export with test users only that no production user was found", () => {
  expect(exportBlock(["app/x.test.ts"])).toEqual(["add:12", "  production: none found", "  tests: app/x.test.ts"]);
});

test("a usage names the files that hand on an export or import its file whole beside 'none found'", () => {
  const block = exportBlock(["app/x.test.ts"], ["lib/index.ts"], ["app/all.ts"]);
  expect(block[0]).toStartWith("Imported whole by app/all.ts");
  expect(block.slice(1)).toEqual(["add:12", "  production: none found", "  tests: app/x.test.ts", "  handed on by: lib/index.ts"]);
});

test("a usage of an export without any user claims no more than that none was found", () => {
  expect(exportBlock([])).toEqual(["add:12", "  production: none found", "  tests: none found"]);
});

test("a usage of a file without export rows names its importers", () => {
  const usage: FileUsage = {
    path: "lib/a.json",
    importedBy: ["app/x.ts"],
    exports: [],
    wholeFileImportedBy: [],
    tests: [],
    indirectTestCount: 0,
  };
  expect(renderFileUsages([usage.path], new Map([[usage.path, usage]]))).toContain("Imported by: app/x.ts\n");
});

test("a path without a usage is said to be no source file of the tree", () => {
  expect(renderFileUsages(["nowhere/x.ts"], new Map())).toContain("# nowhere/x.ts\nNot a source file of the tree.");
});

test("a view with empty interfaces has no heading for them", () => {
  for (const view of [fileView("full"), directoryView("full")]) expect(renderMapViews([{ ...view, interfaces: [] }])).not.toContain("Interfaces");
});
