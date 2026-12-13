import { expect, test } from "bun:test";
import { renderNote } from "../notes/render.ts";
import type { NoteRead } from "../notes/types.ts";
import type { Overview } from "../types.ts";
import { renderMapViews, renderRepositoryIndex } from "./render.ts";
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

test("the index holds one line per directory and file, marking unexplored with ? and stale with !", () => {
  const lines = renderRepositoryIndex(index).trimEnd().split("\n");
  expect(lines).toHaveLength(5);
  expect(lines[0]).toContain("The root.");
  expect(lines.find((line) => line.includes("README.md"))).toContain("Readme.");
  expect(lines.find((line) => line.includes("app/"))).toContain("! The app.");
  expect(lines.find((line) => line.includes("main.ts"))).toContain("?");
  expect(lines.find((line) => line.includes("lib/"))).toContain("?");
});

test("an index without files holds one line per directory", () => {
  const directoriesOnly = { directories: index.directories.map(({ files: _files, ...directory }) => directory) };
  expect(renderRepositoryIndex(directoriesOnly).trimEnd().split("\n")).toHaveLength(3);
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
