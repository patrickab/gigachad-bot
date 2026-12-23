/**
 * Tests of ./report.ts: the likely-cause line of an overviews pass that asked for directories and wrote none.
 *
 * - Builds RunSummary values in memory; finds the extra line by comparing reports, never by its wording
 */
import { describe, expect, test } from "bun:test";
import type { OverviewGroupOutcome } from "./overview-pass.ts";
import { runReport, type FileCounts, type RunSummary } from "./report.ts";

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

function reportLines(outcomes: OverviewGroupOutcome[]): string[] {
  const summary: RunSummary = {
    notes: null,
    overviews: { outcomes, wallTimeSeconds: 1 },
    skipped: [],
    tooLarge: [],
    countsBefore: NO_FILES,
    countsAfter: NO_FILES,
    wallTimeSeconds: 1,
    render: { outDir: "/repository/.docs", files: [], written: [], removed: [], parseErrorFileCount: 0, parseErrorFiles: [] },
    keptWorkDirectory: null,
  };
  return runReport(summary).split("\n");
}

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
