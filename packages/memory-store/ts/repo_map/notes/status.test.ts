import { describe, expect, test } from "bun:test";
import { fileStatus, type FileFacts } from "./status.ts";
import type { FileStatus } from "./types.ts";
import type { NoteBaseline } from "./versions.ts";

const BASELINE: NoteBaseline = { content: "own", imports: { "b.ts": "b1", "c.ts": "c1" } };
const UNCHANGED_HASHES = new Map([
  ["b.ts", "b1"],
  ["c.ts", "c1"],
]);

function facts(overrides: Partial<FileFacts> = {}): FileFacts {
  return { hasHeader: true, contentHash: "own", imports: ["b.ts", "c.ts"], ...overrides };
}

const CASES: Array<[name: string, file: FileFacts, baseline: NoteBaseline | null, hashes: Map<string, string>, expected: FileStatus]> = [
  ["no note, no header", facts({ hasHeader: false }), null, UNCHANGED_HASHES, { state: "unexplored" }],
  ["no note, header", facts(), null, UNCHANGED_HASHES, { state: "current" }],
  ["content differs", facts({ contentHash: "other" }), BASELINE, new Map(), { state: "stale" }],
  ["no content", facts({ contentHash: null, imports: [] }), BASELINE, UNCHANGED_HASHES, { state: "stale" }],
  ["an import's hash differs", facts(), BASELINE, new Map([["b.ts", "b1"], ["c.ts", "c2"]]), { state: "check", changedImports: ["c.ts"] }],
  ["an import is gone", facts({ imports: ["b.ts"] }), BASELINE, new Map([["b.ts", "b1"]]), { state: "check", changedImports: ["c.ts"] }],
  [
    "a new import the baseline lacks",
    facts({ imports: ["b.ts", "c.ts", "a.ts"] }),
    BASELINE,
    new Map([...UNCHANGED_HASHES, ["a.ts", "a1"]]),
    { state: "check", changedImports: ["a.ts"] },
  ],
  [
    "several changes, sorted",
    facts({ imports: ["z.ts", "b.ts"] }),
    BASELINE,
    new Map([["b.ts", "b2"], ["z.ts", "z1"]]),
    { state: "check", changedImports: ["b.ts", "c.ts", "z.ts"] },
  ],
  ["unchanged content and imports", facts({ hasHeader: false }), BASELINE, UNCHANGED_HASHES, { state: "current" }],
];

describe("fileStatus", () => {
  test.each(CASES)("%s", (_name, file, baseline, hashes, expected) => {
    expect(fileStatus(file, baseline, hashes)).toEqual(expected);
  });
});
