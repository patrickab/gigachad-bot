import { expect, test } from "bun:test";
import type { FileNote } from "../notes/types.ts";
import type { Overview, Page, PageFile } from "../types.ts";
import { renderPage } from "./render.ts";

const OVERVIEW_TEXT = "The git helpers.\n\n- Only place that starts git";

function overview(stale: Overview["stale"] = []): Overview {
  return {
    text: OVERVIEW_TEXT,
    parts: { summary: null, description: OVERVIEW_TEXT, boundaries: [], whereToChange: [] },
    version: "v-7f3a",
    author: { role: "coder", id: "task-42" },
    time: "2025-01-02T03:04:05.000Z",
    stale,
  };
}

function page(fields: Partial<Page> = {}): Page {
  return { directory: "ts", commit: "c0ffee", overview: overview(), files: [], children: [], ...fields };
}

test("the overview shows version, author, time and its text unchanged, without stale mark when current", () => {
  const text = renderPage(page());
  for (const part of ["v-7f3a", "coder", "task-42", "2025-01-02T03:04:05.000Z", OVERVIEW_TEXT]) {
    expect(text).toContain(part);
  }
  expect(text).not.toContain("Stale");
  expect(text.endsWith("\n")).toBe(true);
  expect(text.endsWith("\n\n")).toBe(false);
});

test("a stale overview names the path of every reason", () => {
  const stale: Overview["stale"] = [
    { kind: "file_added", path: "ts/new.ts" },
    { kind: "child_overview_replaced", path: "ts/module-map" },
  ];
  const text = renderPage(page({ overview: overview(stale) }));
  expect(text).toContain("Stale");
  expect(text).toContain("ts/new.ts");
  expect(text).toContain("ts/module-map");
});

test("a page without overview says none is written", () => {
  expect(renderPage(page({ overview: null }))).toContain("None written yet");
});

test("a file shows all lines of its header, or its path alone", () => {
  const files = [
    { path: "ts/git.ts", header: "The git helpers.\nThe only place that starts git." },
    { path: "ts/plain.ts", header: null },
  ];
  const lines = renderPage(page({ files })).split("\n");
  const gitIndex = lines.indexOf("- ts/git.ts");
  expect(lines.slice(gitIndex + 1, gitIndex + 3)).toEqual(["  The git helpers.", "  The only place that starts git."]);
  const plainIndex = lines.indexOf("- ts/plain.ts");
  expect(plainIndex).toBeGreaterThan(gitIndex);
  expect(lines[plainIndex + 1] ?? "").not.toMatch(/^ {2}\S/);
});

test("a child shows its overview line, or its path alone", () => {
  const children = [
    { path: "ts/map-facts", overviewLine: "The map facts." },
    { path: "ts/module-map", overviewLine: null },
  ];
  const lines = renderPage(page({ children })).split("\n");
  expect(lines).toContain("- ts/map-facts/ — The map facts.");
  expect(lines).toContain("- ts/module-map/");
});

test("the root has a title", () => {
  const title = renderPage(page({ directory: "" })).split("\n")[0];
  expect(title.replace(/^#+/, "").trim()).not.toBe("");
});

test("a page without files or children leaves those sections out", () => {
  const empty = renderPage(page());
  const withBoth = renderPage(
    page({ files: [{ path: "ts/a.ts", header: null }], children: [{ path: "ts/b", overviewLine: null }] }),
  );
  expect(withBoth).toContain("## Files");
  expect(withBoth).toContain("## Directories");
  expect(empty).not.toContain("## Files");
  expect(empty).not.toContain("## Directories");
});

const NOTE: FileNote = {
  summary: "The git helpers.",
  description: "Starts every git process.",
  consumes: ["the git binary"],
  provides: ["headCommit"],
  invariants: ["the only place that starts git"],
  state: [],
  facts: [],
  version: "n-1",
  author: { role: "coder", id: "task-42" },
  time: "2025-01-02T03:04:05.000Z",
};

/** The lines of the rendered `files`, from the line of `path` up to the next file line. */
function fileBlock(files: PageFile[], path: string): string[] {
  const lines = renderPage(page({ files })).split("\n");
  const start = lines.findIndex((line) => line.startsWith(`- ${path}`));
  const end = lines.findIndex((line, index) => index > start && line.startsWith("- "));
  return lines.slice(start, end === -1 ? undefined : end);
}

test("a noted file shows its note's summary, description and lists indented under its path instead of the header", () => {
  const noted: PageFile = { path: "ts/git.ts", header: "Header line.", note: NOTE, noteStatus: { state: "current" } };
  const block = fileBlock([noted], "ts/git.ts");
  expect(block[0]).toBe("- ts/git.ts");
  const indentedParts = ["  The git helpers.", "  Starts every git process.", "  - the git binary", "  - headCommit", "  - the only place that starts git"];
  for (const part of indentedParts) expect(block).toContain(part);
  expect(block.join("\n")).not.toContain("Header line.");
});

test("a stale noted file shows its marker, a check one its marker and the changed imports", () => {
  const files: PageFile[] = [
    { path: "ts/a.ts", header: null, note: NOTE, noteStatus: { state: "check", changedImports: ["ts/b.ts", "ts/c.ts"] } },
    { path: "ts/git.ts", header: null, note: NOTE, noteStatus: { state: "stale" } },
  ];
  const checkLine = fileBlock(files, "ts/a.ts")[0] as string;
  expect(checkLine).toContain("~");
  expect(checkLine).toContain("ts/b.ts");
  expect(checkLine).toContain("ts/c.ts");
  expect(fileBlock(files, "ts/git.ts")[0]).toContain("!");
});

test("files without note in a page with a noted file still show their header lines or their path alone", () => {
  const files: PageFile[] = [
    { path: "ts/git.ts", header: null, note: NOTE, noteStatus: { state: "current" } },
    { path: "ts/headed.ts", header: "Headed.\nSecond line." },
    { path: "ts/plain.ts", header: null },
  ];
  expect(fileBlock(files, "ts/headed.ts")).toEqual(["- ts/headed.ts", "  Headed.", "  Second line."]);
  const plainBlock = fileBlock(files, "ts/plain.ts");
  expect(plainBlock[0]).toBe("- ts/plain.ts");
  expect(plainBlock.slice(1).filter((line) => line !== "")).toEqual([]);
});
