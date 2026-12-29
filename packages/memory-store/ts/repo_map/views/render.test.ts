import { expect, test } from "bun:test";
import { renderNote } from "../notes/render.ts";
import type { FileInterface, NoteRead } from "../notes/types.ts";
import type { Overview } from "../types.ts";
import type { FileUsage } from "../usage.ts";
import { renderFileUsages, renderMapViews, renderRepositoryIndex } from "./render.ts";
import type { DirectoryMapView, FileMapView, MapViewEntry, RepositoryIndex } from "./types.ts";

const index: RepositoryIndex = {
  directories: [
    { path: "", state: "current", summary: "The root.", files: [{ path: "README.md", status: { state: "current" }, summary: "Readme." }] },
    { path: "app", state: "stale", summary: "The app.", files: [{ path: "app/main.ts", status: { state: "unexplored" }, summary: null }] },
    { path: "lib", state: "unexplored", summary: null, files: [] },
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
    consumes: [],
    provides: [],
    invariants: [],
    state: [],
    facts: [],
    version: "nv-1",
    author: { role: "coder", id: "c-1" },
    time: "2025-01-02T03:04:05.000Z",
  },
  imports: [],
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

function fileView(detail: "summary" | "description"): FileMapView {
  const view: FileMapView = { kind: "file", path: "app/main.ts", status: { state: "current" }, summary: "The app." };
  return detail === "summary" ? view : { ...view, description: "Starts the server." };
}

test("an index without files holds one line per directory", () => {
  const directoriesOnly = { directories: index.directories.map(({ files: _files, ...directory }) => directory) };
  expect(renderRepositoryIndex(directoriesOnly).trimEnd().split("\n")).toHaveLength(3);
});

test("the index renders as nested bullets under the root title, unexplored marked ? and stale !, a bare name where marker and summary are empty", () => {
  const nestedIndex: RepositoryIndex = {
    directories: [
      { path: "", state: "current", summary: "The root.", files: [{ path: "README.md", status: { state: "current" }, summary: "Readme." }] },
      {
        path: "app",
        state: "stale",
        summary: "The app.",
        files: [{ path: "app/main.ts", status: { state: "unexplored" }, summary: null, entry: "Backend app" }],
      },
      {
        path: "app/core",
        state: "current",
        summary: null,
        files: [
          { path: "app/core/util.ts", status: { state: "current" }, summary: null },
          { path: "app/core/cli.ts", status: { state: "current" }, summary: null, entry: "Command line" },
        ],
      },
      { path: "lib", state: "unexplored", summary: null, files: [] },
    ],
  };
  expect(renderRepositoryIndex(nestedIndex)).toBe(
    [
      "- (repository root) — The root.",
      "  - README.md — Readme.",
      "  - app/ — ! The app.",
      "    - main.ts — ? (entry: Backend app)",
      "    - core/",
      "      - util.ts",
      "      - cli.ts (entry: Command line)",
      "  - lib/ — ?",
      "",
    ].join("\n"),
  );
});

test("a mixed list renders every entry in order and an unknown one as a single line naming its path", () => {
  const directory: DirectoryMapView = { kind: "directory", path: "lib", state: "unexplored", summary: null };
  const entries: MapViewEntry[] = [fileView("summary"), { kind: "unknown", path: "nowhere/x.ts" }, directory];
  const text = renderMapViews(entries);
  const unknownLines = text.split("\n").filter((line) => line.includes("nowhere/x.ts"));
  expect(unknownLines).toHaveLength(1);
  expect(unknownLines[0]).toContain("unknown");
  const positions = ["app/main.ts", "nowhere/x.ts", "lib/"].map((part) => text.indexOf(part));
  expect(positions).toEqual([...positions].sort((left, right) => left - right));
  expect(positions[0]).toBeGreaterThanOrEqual(0);
});

test("a summary view shows no description and a description view shows it", () => {
  expect(renderMapViews([fileView("summary")])).not.toContain("Starts the server.");
  expect(renderMapViews([fileView("description")])).toContain("Starts the server.");
  const directory: DirectoryMapView = { kind: "directory", path: "app", state: "stale", summary: "The app." };
  expect(renderMapViews([directory])).not.toContain("Runs the server.");
  expect(renderMapViews([{ ...directory, description: "Runs the server." }])).toContain("Runs the server.");
});

test("a full file view is what renderNote gives for its read", () => {
  const view: FileMapView = { ...fileView("description"), full: noteRead };
  expect(renderMapViews([view])).toBe(renderNote(noteRead));
});

test("a full directory view renders its where-to-change rows and no empty line for a missing description", () => {
  const parts = { summary: "The app.", description: "", boundaries: [], whereToChange: [{ change: "Routes", paths: ["app/routes.ts"] }] };
  const overview: Overview = { ...staleOverview, stale: [], parts };
  const view: DirectoryMapView = {
    kind: "directory",
    path: "app",
    state: "current",
    summary: "The app.",
    full: { overview, subdirectories: [], files: [], entryPoints: [], importsFrom: [], importedBy: [] },
  };
  const text = renderMapViews([view]);
  expect(text).toContain("Where to change");
  expect(text).toContain("- Routes: `app/routes.ts`");
  expect(text).not.toMatch(/\n\n\n/);
  expect(text.endsWith("\n\n")).toBe(false);
});

test("a full directory view holds the interface lines and none of the import information", () => {
  const view: DirectoryMapView = {
    kind: "directory",
    path: "lib",
    state: "current",
    summary: "The lib.",
    full: { overview: { ...staleOverview, stale: [] }, subdirectories: [], files: [], entryPoints: [], importsFrom: ["core"], importedBy: ["app"] },
    interfaces: interfaceRows,
  };
  const text = renderMapViews([view]);
  expect(text).toContain("lib/a.ts:12  add");
  expect(text).not.toMatch(/imports from|imported by|core\/|app\/|×\d+ (files|uses)/i);
});

test("a full directory view shows the overview's version and its stale reasons", () => {
  const view: DirectoryMapView = {
    kind: "directory",
    path: "app",
    state: "stale",
    summary: "The app.",
    description: "Runs the server.",
    full: { overview: staleOverview, subdirectories: [], files: [], entryPoints: ["app/main.ts"], importsFrom: ["lib"], importedBy: [] },
  };
  const text = renderMapViews([view]);
  expect(text).toContain("ov-7");
  expect(text).toContain("app/new.ts");
  expect(text).toContain("Runs the server.");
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
  const fileText = renderMapViews([{ ...fileView("description"), full: noteRead, interfaces: interfaceRows }]);
  const directory: DirectoryMapView = { kind: "directory", path: "lib", state: "unexplored", summary: null, interfaces: interfaceRows };
  const directoryText = renderMapViews([directory]);

  for (const text of [fileText, directoryText]) {
    const lines = text.trimEnd().split("\n");
    expect(lines.slice(-rowLines.length)).toEqual(rowLines);
  }
  expect(fileText.startsWith(renderNote(noteRead).trimEnd())).toBe(true);
});

test("a row's location is <path>:<start>-<end> for a multi-line definition, <path>:<line> for one line, <path> without a line", () => {
  const rowsWithLines = (line: number | null, endLine: number | null) => interfaceRows.slice(0, 1).map((row) => ({ ...row, line, endLine }));
  const locationOf = (line: number | null, endLine: number | null) => {
    const directory: DirectoryMapView = { kind: "directory", path: "lib", state: "unexplored", summary: null, interfaces: rowsWithLines(line, endLine) };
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

test("a view with absent or empty interfaces renders exactly its former text", () => {
  const directory: DirectoryMapView = { kind: "directory", path: "lib", state: "unexplored", summary: null };
  const views: MapViewEntry[] = [fileView("summary"), fileView("description"), { ...fileView("description"), full: noteRead }, directory];
  for (const view of views) {
    expect(renderMapViews([{ ...view, interfaces: [] } as MapViewEntry])).toBe(renderMapViews([view]));
  }
  expect(renderMapViews([{ ...fileView("description"), full: noteRead, interfaces: [] }])).toBe(renderNote(noteRead));
});
