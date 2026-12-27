/**
 * The shapes of the check of a map's pages: records, verdicts, options and outcomes. A page is one stored file note or
 * directory overview; its path is repository-relative, "" the root overview.
 */
import type { FindingProposal } from "memory-store/exploration";
import type { ScoutRun } from "../scouting/types.ts";

export type PageKind = "note" | "overview";

/** A page's text and the source it describes, as of one moment. */
export interface PageState {
  kind: PageKind;
  path: string;
  /** Of the text alone: a confirmation keeps it. */
  textDigest: string;
  /** A note: of the file's content. An overview: of every file of the map below the directory. */
  sourceDigest: string;
}

export interface SourceLine {
  path: string;
  /** 1-based. */
  line: number;
}

export const ERROR_KINDS = ["absolute", "missing-condition", "wrong-actor", "outdated", "repeats-documentation", "other"] as const;
export type ErrorKind = (typeof ERROR_KINDS)[number];

/** One wrong claim of a page and what replaced it. */
export interface Correction {
  kind: PageKind;
  path: string;
  claim: string;
  correction: string;
  errorKind: ErrorKind;
  evidence: SourceLine[];
}

/** A wrong docstring, comment or README line a scout met; listed, never changed. */
export interface WrongDocumentation {
  place: SourceLine;
  claim: string;
  correction: string;
  errorKind: ErrorKind;
  evidence: SourceLine[];
}

export interface StartedCheck {
  scoutId: string;
  /** As they were before the job's first scout. */
  pages: PageState[];
  /** The memory_store path of the exploration its findings go to; null: it was asked for none. */
  exploration: string | null;
}

export interface SettledCheck {
  scoutId: string;
  checked: PageState[];
  corrections: Correction[];
  wrongDocumentation: WrongDocumentation[];
}

export interface PageVerdict {
  path: string;
  isCorrected: boolean;
  errors: Omit<Correction, "kind" | "path">[];
  /** Kept sentences with an absolute word, each with the search for a counterexample. */
  absolutes: { claim: string; search: string }[];
}

export interface Verdicts {
  pages: PageVerdict[];
  wrongDocumentation: WrongDocumentation[];
  /** null when the block has no such list. */
  findings: FindingProposal[] | null;
}

export interface UncheckedPage {
  kind: PageKind;
  path: string;
  reason: string;
}

/** The result of one job, or of one collected scout of an earlier run. */
export interface CheckGroupOutcome {
  kind: PageKind;
  /** 1-based over the whole check. */
  index: number;
  checked: string[];
  /** A page of a collected scout that a later job took over is listed in that job's group only. */
  unchecked: UncheckedPage[];
  corrections: Correction[];
  wrongDocumentation: WrongDocumentation[];
  /** Findings newly added to the exploration. */
  findingCount: number;
  scoutRuns: ScoutRun[];
}

export interface CheckOutcome {
  /** Per collected earlier scout, then per started job, then the held pages as one group without scouts. */
  groups: CheckGroupOutcome[];
  /** Checked before with unchanged text and source, apart from the pages of a collected scout. */
  alreadyChecked: string[];
  /** In scope, but no scout can check them. */
  uncheckable: UncheckedPage[];
}

export interface CheckPassOptions {
  repositoryDir: string;
  factoryCommand: string;
  workDirectory: string;
  targetTokens: number;
  /** Files and directories, each with everything below. */
  scope: readonly string[];
  /** Exactly these pages, a directory without what lies below it; empty: use `scope`. */
  pages: readonly string[];
  /** Pages whose writing scout may still run: they get no scout and stay unchecked. */
  heldPaths?: readonly string[];
  /** The memory_store path of the started exploration to report findings into; null: none are asked for. */
  exploration: string | null;
}

/** What a check would do. */
export interface CheckPlan {
  kind: PageKind;
  groups: string[][];
  alreadyChecked: string[];
  uncheckable: UncheckedPage[];
}
