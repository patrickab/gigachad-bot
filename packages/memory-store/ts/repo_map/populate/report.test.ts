/**
 * Tests of ./report.ts: the likely-cause line of an overviews pass that asked for directories and wrote none, and what
 * the section of a check names.
 *
 * - Builds the summaries in memory; finds the likely-cause line by comparing reports, never by its wording
 * - A check's section is searched for the paths, reasons, evidence and counts given to it, not for its titles
 */
import { describe, expect, test } from "bun:test";
import type { Correction, ErrorKind } from "../checks/types.ts";
import type { OverviewGroupOutcome } from "./overview-pass.ts";
import { dryRunListing, runReport, type CheckSummary, type FileCounts, type RunSummary } from "./report.ts";

const NO_FILES: FileCounts = { states: { unexplored: 0, stale: 0, check: 0, current: 0 }, withNote: 0, withoutNote: 0 };
const VIEW_TOKENS = 10;

/** One group of directory `index`: written or missed; scoutRuns left empty so the scout count is equal across reports. */
function overviewOutcome(index: number, directory: string, isWritten: boolean): OverviewGroupOutcome {
  return {
    group: { index, depth: 1, directories: [{ path: directory, tokens: VIEW_TOKENS }], tokens: VIEW_TOKENS },
    written: isWritten ? [directory] : [],
    missed: isWritten ? [] : [directory],
    scoutRuns: [],
  };
}

/** Of a run in which no pass ran. */
const EMPTY_RUN: RunSummary = {
  notes: null,
  noteCheck: null,
  overviews: null,
  overviewCheck: null,
  skipped: [],
  tooLarge: [],
  countsBefore: NO_FILES,
  countsAfter: NO_FILES,
  wallTimeSeconds: 1,
  render: { outDir: "/repository/.docs", files: [], written: [], removed: [], parseErrorFileCount: 0, parseErrorFiles: [] },
  keptWorkDirectory: null,
};

function reportLines(outcomes: OverviewGroupOutcome[]): string[] {
  return runReport({ ...EMPTY_RUN, overviews: { outcomes, wallTimeSeconds: 1 } }).split("\n");
}

function noteCorrection(path: string, errorKind: ErrorKind): Correction {
  return {
    kind: "note",
    path,
    claim: `wrong claim\nof ${path}`,
    correction: `new text of ${path}`,
    errorKind,
    evidence: [{ path: "src/evidence.ts", line: 12 }, { path: "src/other.ts", line: 3 }],
  };
}

const NOTE_CHECK: CheckSummary = {
  groups: [
    {
      kind: "note",
      index: 1,
      checked: ["src/a.ts", "src/b.ts"],
      unchecked: [{ kind: "note", path: "src/unchecked.ts", reason: "its verdict is missing" }],
      corrections: [noteCorrection("src/a.ts", "outdated"), noteCorrection("src/b.ts", "absolute")],
      wrongDocumentation: [
        {
          place: { path: "src/README.md", line: 22 },
          claim: "wrong readme sentence",
          correction: "right readme sentence",
          errorKind: "wrong-actor",
          evidence: [{ path: "src/a.ts", line: 7 }],
        },
      ],
      scoutRuns: [{ scoutId: "scout-1", failure: "scout scout-1 timed out", costDollars: 0.5, report: null, mayStillRun: true }],
    },
    {
      kind: "note",
      index: 2,
      checked: ["src/c.ts"],
      unchecked: [],
      corrections: [noteCorrection("src/c.ts", "absolute")],
      wrongDocumentation: [],
      scoutRuns: [{ scoutId: "scout-2", failure: null, costDollars: 0.25, report: "done", mayStillRun: false }],
    },
  ],
  alreadyChecked: ["src/settled.ts"],
  uncheckable: [{ kind: "note", path: "src/huge.ts", reason: "too large for a scout" }],
  wallTimeSeconds: 42,
};

describe("runReport's likely-cause line of the overviews pass", () => {
  const missedGroup = overviewOutcome(1, "a", false);
  const writtenGroup = overviewOutcome(2, "b", true);
  const noneWritten = reportLines([missedGroup]);
  const oneWritten = reportLines([missedGroup, writtenGroup]);
  const linesOnlyWhenNoneWritten = noneWritten.filter((line) => !oneWritten.includes(line));

  test("appears as one more line when every asked directory is missed, not when one is written", () => {
    expect(linesOnlyWhenNoneWritten).toHaveLength(1);
  });

  test("does not appear when the pass asked for no directory", () => {
    const noneAsked = reportLines([]);

    expect(noneAsked).not.toContain(linesOnlyWhenNoneWritten[0]);
  });
});

describe("runReport's section of a check", () => {
  const report = runReport({ ...EMPTY_RUN, noteCheck: NOTE_CHECK });
  const lines = report.split("\n");

  test.each([
    ["a page left unchecked", ["src/unchecked.ts", "its verdict is missing"]],
    ["a page no scout can check", ["src/huge.ts", "too large for a scout"]],
    ["the corrections per kind, the most frequent first", ["absolute 2, outdated 1"]],
    ["a correction's page and kind", ["src/a.ts", "outdated"]],
    ["a correction's claim on one line", ["wrong claim of src/a.ts"]],
    ["a correction's evidence", ["src/evidence.ts:12", "src/other.ts:3"]],
    ["a wrong documentation's place and kind", ["src/README.md:22", "wrong-actor"]],
    ["the cost of all its scouts", ["$0.75"]],
    ["a scout's failure", ["scout scout-1 timed out"]],
  ])("names %s", (_name, texts) => {
    expect(lines.filter((line) => texts.every((text) => line.includes(text)))).not.toBeEmpty();
  });

  test.each(["src/c.ts", "src/settled.ts", "new text of src/c.ts", "wrong readme sentence", "right readme sentence", "src/a.ts:7"])(
    "holds %s",
    (text) => {
      expect(report).toContain(text);
    },
  );

  test("names a deleted claim's correction and the root overview", () => {
    const deletion: Correction = { ...noteCorrection("", "other"), kind: "overview", correction: "" };
    const group = { ...NOTE_CHECK.groups[1]!, corrections: [deletion] };
    const overviewReport = runReport({ ...EMPTY_RUN, overviewCheck: { ...NOTE_CHECK, groups: [group] } });

    expect(overviewReport).toContain("- . (other)");
    expect(overviewReport).toContain("(claim deleted)");
  });

  test("is absent when no check ran", () => {
    const checkTitle = lines[0]!;
    const linesWithoutCheck = runReport(EMPTY_RUN).split("\n");

    expect(linesWithoutCheck).not.toContain(checkTitle);
    expect(linesWithoutCheck).toEqual(lines.slice(-linesWithoutCheck.length));
  });
});

test("dryRunListing shows the groups a check would start and the pages it would leave out", () => {
  const listing = dryRunListing({
    notesGroups: null,
    noteCheck: null,
    overviewGroups: null,
    overviewCheck: {
      kind: "overview",
      groups: [["src/lib", "src/app"], [""]],
      alreadyChecked: ["docs"],
      uncheckable: [{ kind: "overview", path: "scripts", reason: "no overview" }],
    },
    skipped: [],
    tooLarge: [],
  });

  for (const text of ["1. src/lib, src/app", "2. .", "- docs", "- scripts: no overview"]) expect(listing).toContain(text);
});
