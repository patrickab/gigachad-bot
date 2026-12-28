/**
 * Tests of ./report.ts: the likely-cause line of an overviews pass that asked for directories and wrote none, what the
 * section of a check names, and what an exploring run adds.
 *
 * - Builds the summaries in memory; finds the likely-cause line by comparing reports, never by its wording
 * - A check's section is searched for the paths, reasons, evidence and counts given to it, not for its titles
 * - The sections of the exploring passes are compared as whole text: each pass words its own, and together they must read as one
 */
import { describe, expect, test } from "bun:test";
import type { Correction, ErrorKind } from "../checks/types.ts";
import { decouplingPass } from "../explore/decoupling-pass.ts";
import { explainPass } from "../explore/explain-pass.ts";
import type { DecouplingOutcome, DecouplingPlan, ExplainOutcome, ExplainPlan, WorkflowOutcome, WorkflowPlan } from "../explore/types.ts";
import { workflowPass } from "../explore/workflow-pass.ts";
import type { ScoutRun } from "../scouting/types.ts";
import type { OverviewGroupOutcome } from "./overview-pass.ts";
import {
  dryRunListing,
  runReport,
  type CheckSummary,
  type DryRunSummary,
  type FileCounts,
  type RunSummary,
} from "./report.ts";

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
  exploringPasses: [],
  skipped: [],
  tooLarge: [],
  countsBefore: NO_FILES,
  countsAfter: NO_FILES,
  wallTimeSeconds: 1,
  render: { outDir: "/repository/.docs", files: [], written: [], removed: [], parseErrorFileCount: 0, parseErrorFiles: [] },
  keptWorkDirectory: null,
  explorationReport: null,
};

const EMPTY_DRY_RUN: DryRunSummary = {
  notesGroups: null,
  noteCheck: null,
  overviewGroups: null,
  overviewCheck: null,
  exploringPlans: [],
  skipped: [],
  tooLarge: [],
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
      findingCount: 0,
      scoutRuns: [{ scoutId: "scout-1", failure: "scout scout-1 timed out", costDollars: 0.5, report: null, answer: null, mayStillRun: true }],
    },
    {
      kind: "note",
      index: 2,
      checked: ["src/c.ts"],
      unchecked: [],
      corrections: [noteCorrection("src/c.ts", "absolute")],
      wrongDocumentation: [],
      findingCount: 0,
      scoutRuns: [{ scoutId: "scout-2", failure: null, costDollars: 0.25, report: "done", answer: null, mayStillRun: false }],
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

describe("runReport of an exploring run", () => {
  const failedScout: ScoutRun = { scoutId: "scout-9", failure: "scout scout-9 broke", costDollars: 1.5, report: null, answer: null, mayStillRun: false };
  const EXPLORATION_REPORT = "# Exploration\n\n## Rejected\n- f-2: a title\n";
  const workflowOutcome: WorkflowOutcome = {
    listFailure: "the list was\nunusable",
    explored: ["send a chat"],
    alreadyExplored: ["open a file"],
    unexplored: [{ name: "merge a task", reason: "its scout\ntimed out" }],
    findingCount: 3,
    scoutRuns: [failedScout],
  };
  const decouplingOutcome: DecouplingOutcome = {
    examined: ["src/lib"],
    alreadyExamined: ["src/app"],
    unexamined: [{ name: "src/base", reason: "no JSON block" }],
    findingCount: 4,
    scoutRuns: [],
  };
  const explainOutcome: ExplainOutcome = {
    confirmed: ["f-1"],
    rejected: ["f-2"],
    duplicates: ["f-3"],
    closed: ["f-5"],
    unchecked: [{ name: "f-4", reason: "named twice" }],
    scoutRuns: [],
  };
  const exploringRun: RunSummary = {
    ...EMPTY_RUN,
    exploringPasses: [
      { pass: workflowPass, outcome: workflowOutcome, wallTimeSeconds: 61 },
      { pass: decouplingPass, outcome: decouplingOutcome, wallTimeSeconds: 62 },
      { pass: explainPass, outcome: explainOutcome, wallTimeSeconds: 63 },
    ],
    keptWorkDirectory: "/tmp/work",
    explorationReport: EXPLORATION_REPORT,
  };
  const report = runReport(exploringRun);
  const lines = report.split("\n");

  test.each([
    ["a failed workflow list", ["the list was unusable"]],
    ["an explored workflow", ["send a chat"]],
    ["a workflow explored before", ["open a file"]],
    ["an unexplored workflow with its reason", ["merge a task", "its scout timed out"]],
    ["an examined folder", ["src/lib"]],
    ["a folder examined before", ["src/app"]],
    ["an unexamined folder with its reason", ["src/base", "no JSON block"]],
    ["an unchecked finding with its reason", ["f-4", "named twice"]],
    ["a closed finding", ["f-5"]],
    ["a confirmed finding", ["f-1"]],
    ["a duplicate finding", ["f-3"]],
    ["a scout's failure", ["scout scout-9 broke"]],
    ["the cost", ["$1.50"]],
    ["the wall time of a pass", ["62.0 s"]],
  ])("names %s", (_name, texts) => {
    expect(lines.filter((line) => texts.every((text) => line.includes(text)))).not.toBeEmpty();
  });

  test("words every pass in run order", () => {
    expect(report).toStartWith(
      [
        "Workflow pass:",
        "Listing the workflows failed, so others can be unexplored: the list was unusable",
        "  scout failure: scout scout-9 broke",
        "Explored:",
        "  - send a chat",
        "Explored before, in any scope:",
        "  - open a file",
        "Left unexplored:",
        "  - merge a task: its scout timed out",
        "Findings added in this run: 3",
        "Scouts started or collected from an earlier run: 1",
        "Wall time of the workflow pass: 61.0 s",
        "Scout cost: $1.50",
        "Decoupling pass:",
        "Examined:",
        "  - src/lib",
        "Skipped as already examined:",
        "  - src/app",
        "Left unexamined:",
        "  - src/base: no JSON block",
        "Findings added in this run: 4",
        "Scouts started or collected from an earlier run: 0",
        "Wall time of the decoupling pass: 62.0 s",
        "Explain pass:",
        "Confirmed:",
        "  - f-1",
        "Rejected:",
        "  - f-2",
        "Closed:",
        "  - f-5",
        "Duplicates:",
        "  - f-3",
        "Left unchecked in the scope:",
        "  - f-4: named twice",
        "Scouts started or collected from an earlier run: 0",
        "Wall time of the explain pass: 63.0 s",
        "Files before: ",
      ].join("\n"),
    );
  });

  test("ends with the exploration's report, unchanged", () => {
    expect(report.endsWith(`\n${EXPLORATION_REPORT}`)).toBeTrue();
  });

  test("adds one line with the number of findings to a check", () => {
    const [firstGroup, ...otherGroups] = NOTE_CHECK.groups;
    const findingCheck = { ...NOTE_CHECK, groups: [{ ...firstGroup!, findingCount: 17 }, ...otherGroups] };
    const withoutExploration = runReport({ ...EMPTY_RUN, noteCheck: NOTE_CHECK }).split("\n");
    const exploring = runReport({ ...EMPTY_RUN, noteCheck: findingCheck, explorationReport: "" }).split("\n");
    const addedLines = exploring.filter((line) => line !== "" && !withoutExploration.includes(line));

    expect(addedLines).toEqual([expect.stringContaining("17")]);
  });
});

test("runReport of a run without an exploration prints only what it printed before", () => {
  const check: CheckSummary = { groups: [], alreadyChecked: [], uncheckable: [], wallTimeSeconds: 2 };

  expect(runReport({ ...EMPTY_RUN, noteCheck: check })).toBe(
    [
      "Check of notes:",
      "Checked: none",
      "Skipped as already checked: none",
      "Left unchecked: none",
      "Not checkable: none",
      "Corrections: none",
      "Wrong docstrings, comments and READMEs: none",
      "Scouts started or collected from an earlier run: 0",
      "Wall time of the check of notes: 2.0 s",
      "Files before: unexplored 0, stale 0, check 0, current 0; with a note 0, without 0",
      "Files after: unexplored 0, stale 0, check 0, current 0; with a note 0, without 0",
      "Wall time: 1.0 s",
      "Render: /repository/.docs",
      "Rendered files written: none",
      "Rendered files removed: none",
      "",
    ].join("\n"),
  );
});

describe("dryRunListing of an exploring run", () => {
  const workflowPlan: WorkflowPlan = { workflows: ["send a chat"], alreadyExplored: ["open a file"] };
  const decouplingPlan: DecouplingPlan = { groups: [["src/lib", "src/app"], ["."]], alreadyExamined: ["docs"] };
  const explainPlan: ExplainPlan = { groups: [["f-1", "f-2"]] };
  const planned = dryRunListing({
    ...EMPTY_DRY_RUN,
    exploringPlans: [
      { pass: workflowPass, plan: workflowPlan },
      { pass: decouplingPass, plan: decouplingPlan },
      { pass: explainPass, plan: explainPlan },
    ],
  });

  test.each(["- send a chat", "- open a file", "1. src/lib, src/app", "2. .", "- docs", "1. f-1, f-2"])("holds %s", (text) => {
    expect(planned).toContain(text);
  });

  test("words every plan in run order", () => {
    expect(planned).toBe(
      [
        "Dry run: nothing started, nothing written.",
        "Workflow pass (planned from the exploration as it is now):",
        "Workflows to explore:",
        "  - send a chat",
        "Explored before, in any scope:",
        "  - open a file",
        "Decoupling pass (planned from the map and the exploration as they are now):",
        "Groups:",
        "  1. src/lib, src/app",
        "  2. .",
        "Already examined:",
        "  - docs",
        "Explain pass (planned from the findings recorded so far):",
        "Groups:",
        "  1. f-1, f-2",
        "",
      ].join("\n"),
    );
  });

  test("tells a workflow list still to be made from an empty one", () => {
    const listingOf = (plan: WorkflowPlan): string => dryRunListing({ ...EMPTY_DRY_RUN, exploringPlans: [{ pass: workflowPass, plan }] });

    expect(listingOf({ workflows: null, alreadyExplored: [] })).not.toBe(listingOf({ workflows: [], alreadyExplored: [] }));
  });
});

test("dryRunListing shows the groups a check would start and the pages it would leave out", () => {
  const listing = dryRunListing({
    ...EMPTY_DRY_RUN,
    overviewCheck: {
      kind: "overview",
      groups: [["src/lib", "src/app"], [""]],
      alreadyChecked: ["docs"],
      uncheckable: [{ kind: "overview", path: "scripts", reason: "no overview" }],
    },
  });

  for (const text of ["1. src/lib, src/app", "2. .", "- docs", "- scripts: no overview"]) expect(listing).toContain(text);
});
