/**
 * Reads the verdicts of a checking scout: the last fenced `json` block of its report, as typed values.
 *
 * - Checks the block's shape only; whether a verdict fits the stored page is judged by the check pass
 * - Refuses the whole block at its first fault, with an error naming the place, so nothing half read is recorded
 * - The block names the root overview "."; it is answered as "", the map's own path for it
 * - `findings` is null for a block without that list: whether one is required depends on the run, so the caller decides
 * - Consumes the shapes of ts/checks/types.ts, the block's readers of ts/populate/report-block.ts and the findings'
 *   reader of ts/explore/findings.ts; provides `parseVerdicts` to the check pass
 */
import { findingsAt } from "../explore/findings.ts";
import { choiceAt, lastJsonBlock, listAt, objectAt, textAt, wrongValue } from "../populate/report-block.ts";
import { ERROR_KINDS, type ErrorKind, type PageVerdict, type SourceLine, type Verdicts, type WrongDocumentation } from "./types.ts";

const ROOT_IN_REPORT = ".";
const VERDICTS = ["holds", "corrected"] as const;

/** Throws an Error saying what is wrong with the block. */
export function parseVerdicts(report: string): Verdicts {
  const block = objectAt(lastJsonBlock(report), "the block");
  return {
    pages: listAt(block.pages, "pages", pageVerdictAt),
    wrongDocumentation: listAt(block.documentation, "documentation", wrongDocumentationAt),
    findings: block.findings === undefined ? null : findingsAt(block.findings, "findings"),
  };
}

function pageVerdictAt(value: unknown, place: string): PageVerdict {
  const page = objectAt(value, place);
  const path = textAt(page.path, `${place}.path`);
  return {
    path: path === ROOT_IN_REPORT ? "" : path,
    isCorrected: choiceAt(page.verdict, `${place}.verdict`, VERDICTS) === "corrected",
    errors: listAt(page.errors, `${place}.errors`, (error, errorPlace) => claimErrorAt(objectAt(error, errorPlace), errorPlace)),
    absolutes: listAt(page.absolutes, `${place}.absolutes`, absoluteAt),
  };
}

function wrongDocumentationAt(value: unknown, place: string): WrongDocumentation {
  const documentation = objectAt(value, place);
  return { place: sourceLineAt(documentation, place), ...claimErrorAt(documentation, place) };
}

/** What an error of a page and a wrong documentation have in common. */
function claimErrorAt(error: Record<string, unknown>, place: string): PageVerdict["errors"][number] {
  const evidence = listAt(error.evidence, `${place}.evidence`, sourceLineAt);
  if (evidence.length === 0) throw new Error(`${place}.evidence is empty, expected at least one source line`);
  return {
    claim: textAt(error.claim, `${place}.claim`),
    correction: correctionAt(error.correction, `${place}.correction`),
    errorKind: choiceAt<ErrorKind>(error.kind, `${place}.kind`, ERROR_KINDS),
    evidence,
  };
}

function absoluteAt(value: unknown, place: string): PageVerdict["absolutes"][number] {
  const absolute = objectAt(value, place);
  return { claim: textAt(absolute.claim, `${place}.claim`), search: textAt(absolute.search, `${place}.search`) };
}

function sourceLineAt(value: unknown, place: string): SourceLine {
  const { path, line } = objectAt(value, place);
  const isLineNumber = typeof line === "number" && Number.isInteger(line) && line >= 1;
  if (!isLineNumber) throw wrongValue(line, `${place}.line`, "a line number from 1");
  return { path: textAt(path, `${place}.path`), line };
}

/** May be empty: a wrong claim that was deleted has no text now. */
function correctionAt(value: unknown, place: string): string {
  if (typeof value !== "string") throw wrongValue(value, place, "a text");
  return value;
}
