/**
 * Shapes shared by the check of a map's pages: records, verdicts and the check pass (no behaviour).
 *
 * - A page is one stored file note or one stored directory overview; its path is repository-relative, "" the root overview
 * - The record shapes are stored as JSON in the map's store, so changing one changes what earlier records mean
 * - Consumes the kinds of errors of the checking scouts' contract, the scout run of ts/scouting/types.ts and the finding of
 *   the exploration plugin (types only)
 * - Provides the shapes to the other modules of ts/checks and to the report of `repo-map populate`
 */
import { ERROR_KINDS } from "agent-definitions/contracts";
import type { FindingProposal } from "memory-store/exploration";
import type { ScoutRun } from "../scouting/types.ts";

export type PageKind = "note" | "overview";

/** A page as it stood at one moment: its text and the source it describes. */
export interface PageState {
  kind: PageKind;
  path: string;
  /** Of the text alone: a confirmation keeps it, any changed word changes it. */
  textDigest: string;
  /** A note: the file's content hash. An overview: of path and content hash of every file of the map below the directory. */
  sourceDigest: string;
}

export interface SourceLine {
  path: string;
  /** 1-based. */
  line: number;
}

export { ERROR_KINDS };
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
  /** The memory_store path of the exploration its findings go to, whichever run collects the scout; null: it was asked for none. */
  exploration: string | null;
}

export interface SettledCheck {
  scoutId: string;
  checked: PageState[];
  corrections: Correction[];
  wrongDocumentation: WrongDocumentation[];
}

export interface PageVerdict {
  /** As in PageState: "" is the root overview. */
  path: string;
  isCorrected: boolean;
  errors: Omit<Correction, "kind" | "path">[];
  /** Kept sentences with an absolute word, each with the search for a counterexample. */
  absolutes: { claim: string; search: string }[];
}

export interface Verdicts {
  pages: PageVerdict[];
  wrongDocumentation: WrongDocumentation[];
  /** What an exploring scout found about the code; null when the answer has no such list. */
  findings: FindingProposal[] | null;
}

export interface UncheckedPage {
  kind: PageKind;
  path: string;
  reason: string;
}

/** What one job, or one collected scout of an earlier run, settled. */
export interface CheckGroupOutcome {
  kind: PageKind;
  /** 1-based over the whole check. */
  index: number;
  checked: string[];
  /** Still unchecked at the end of the run: a page of a collected scout that a later job took over is told in that job's group only. */
  unchecked: UncheckedPage[];
  corrections: Correction[];
  wrongDocumentation: WrongDocumentation[];
  /** Findings added to the exploration, without those it held already. */
  findingCount: number;
  scoutRuns: ScoutRun[];
}

export interface CheckOutcome {
  /** One group per collected earlier scout, then per started job; last, when there are any, the held pages (`heldPaths`) as one group without scouts, all unchecked. */
  groups: CheckGroupOutcome[];
  /** Skipped: checked before against unchanged text and source; not the pages of a collected scout, which its group holds. */
  alreadyChecked: string[];
  /** In scope, but no scout can check it: no note or overview, skipped by Repomix, too large. */
  uncheckable: UncheckedPage[];
}

export interface CheckPassOptions {
  repositoryDir: string;
  factoryCommand: string;
  workDirectory: string;
  targetTokens: number;
  /** Files and directories, each with everything below. */
  scope: readonly string[];
  /** Exactly these pages, a directory without what lies below it, "" = root; empty = use `scope`. */
  pages: readonly string[];
  /** Of the kind checked, "" = root: pages whose writing scout may still run. They get no scout and stay unchecked. Default none. */
  heldPaths?: readonly string[];
  /** The memory_store path of the started exploration the scouts report findings into; null: they are asked for none. */
  exploration: string | null;
}

/** What a check would do, for a dry run. */
export interface CheckPlan {
  kind: PageKind;
  groups: string[][];
  alreadyChecked: string[];
  uncheckable: UncheckedPage[];
}
