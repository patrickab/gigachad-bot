import { expect, test } from "bun:test";
import { noteLines, renderNote, renderWrittenNote, stateMarker } from "./render.ts";
import type { FileNote, NoteRead } from "./types.ts";

function fullNote(fields: Partial<FileNote> = {}): FileNote {
  return {
    summary: "The git helpers of repo-map.",
    description: "Starts every git process.\nNothing else does.",
    consumes: ["the git binary"],
    provides: ["trackedFiles"],
    invariants: ["only place that spawns git"],
    state: ["no cache between calls"],
    facts: ["paths are POSIX"],
    version: "v-9c1e",
    author: { role: "coder", id: "task-42" },
    time: "2025-01-02T03:04:05.000Z",
    ...fields,
  };
}

function read(fields: Partial<NoteRead> = {}): NoteRead {
  const note = fields.note === undefined ? fullNote() : fields.note;
  return {
    path: "ts/git.ts",
    status: { state: "current" },
    summary: note?.summary ?? null,
    note,
    imports: ["ts/types.ts"],
    importedBy: ["ts/cli.ts", "ts/index.ts"],
    contentHash: "ab12cd34",
    ...fields,
  };
}

test("a read shows every part of its note but summary and entry, which its heading shows, its metadata, imports and importers", () => {
  const text = renderNote(read());
  const note = fullNote();
  const parts = [
    "Starts every git process.",
    "Nothing else does.",
    ...note.consumes,
    ...note.provides,
    ...note.invariants,
    ...note.state,
    ...note.facts,
    note.version,
    note.author.role,
    note.author.id,
    note.time,
    "ab12cd34",
    "ts/types.ts",
    "ts/cli.ts",
    "ts/index.ts",
  ];
  for (const part of parts) expect(text).toContain(part);
  expect(text).not.toContain(note.summary);
});

test("the written note is the state and the whole note, without content hash, imports and importers", () => {
  const text = renderWrittenNote(read({ status: { state: "stale" }, carriedFrom: "ts/old-git.ts" }));
  const note = fullNote();
  for (const part of ["stale", note.version, "Nothing else does.", ...note.consumes, ...note.facts, "ts/old-git.ts"]) expect(text).toContain(part);
  for (const absent of ["ab12cd34", "ts/types.ts", "ts/cli.ts"]) expect(text).not.toContain(absent);
});

test("a check state names its changed imports and a stale state differs from current", () => {
  const checkText = renderNote(read({ status: { state: "check", changedImports: ["ts/changed-a.ts", "ts/changed-b.ts"] } }));
  expect(checkText).toContain("ts/changed-a.ts");
  expect(checkText).toContain("ts/changed-b.ts");

  const staleText = renderNote(read({ status: { state: "stale" } }));
  const currentText = renderNote(read());
  expect(staleText).toContain("stale");
  expect(currentText).not.toContain("stale");
});

test("empty optional lists leave no heading behind", () => {
  const sparse = fullNote({ invariants: [], state: [], facts: [] });
  const withLists = renderNote(read());
  const withoutLists = renderNote(read({ note: sparse }));
  for (const heading of ["Invariants", "State:", "Facts"]) {
    expect(withLists).toContain(heading);
    expect(withoutLists).not.toContain(heading);
  }
});

test("a file without note says none exists", () => {
  const text = renderNote(read({ note: null, summary: "The header's first line." }));
  expect(text).toContain("None written yet.");
  for (const absent of ["v-9c1e", "task-42", fullNote().summary]) expect(text).not.toContain(absent);
});

test("the parts-only form holds the note's text and nothing of the file's state", () => {
  const note = fullNote();
  const text = noteLines(note).join("\n");
  for (const part of [note.summary, "Nothing else does.", ...note.consumes, ...note.facts]) expect(text).toContain(part);
  for (const absent of [note.version, note.author.id, note.time, "ab12cd34", "ts/cli.ts"]) {
    expect(text).not.toContain(absent);
  }
});

test("each state has its marker", () => {
  expect(stateMarker({ state: "unexplored" })).toBe("?");
  expect(stateMarker({ state: "stale" })).toBe("!");
  expect(stateMarker({ state: "check", changedImports: ["ts/a.ts"] })).toBe("~");
  expect(stateMarker({ state: "current" })).toBe("");
});

test("a carried note names its earlier path; a read without carriedFrom renders as before", () => {
  const plain = renderNote(read());
  const carried = renderNote(read({ carriedFrom: "ts/old-git.ts" }));
  expect(carried).toContain("ts/old-git.ts");
  expect(plain).not.toContain("ts/old-git.ts");
  expect(plain).not.toContain("Carried");
});

test("a note with an entry shows its entry line; a note without entry renders as before", () => {
  const withEntry = fullNote({ entry: "Backend app" });
  expect(noteLines(withEntry).join("\n")).toContain("Backend app");
  const withoutEntryLine = noteLines(withEntry).filter((line) => !line.includes("Backend app"));
  expect(noteLines(fullNote())).toEqual(withoutEntryLine);
});
