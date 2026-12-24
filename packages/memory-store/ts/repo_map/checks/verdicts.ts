/**
 * Reads the verdicts of a checking scout: the last fenced `json` block of its report, as typed values.
 *
 * - Checks the block's shape only; whether a verdict fits the stored page is judged by the check pass
 * - Refuses the whole block at its first fault, with an error naming the place, so nothing half read is recorded
 * - The block names the root overview "."; it is answered as "", the map's own path for it
 * - Consumes the shapes of ts/checks/types.ts; provides `parseVerdicts` to the check pass
 */
import { ERROR_KINDS, type ErrorKind, type PageVerdict, type SourceLine, type Verdicts, type WrongDocumentation } from "./types.ts";

const BLOCK_START = /^\s*```json\s*$/;
const BLOCK_END = /^\s*```\s*$/;
const ROOT_IN_REPORT = ".";
const VERDICTS = ["holds", "corrected"] as const;

type JsonObject = Record<string, unknown>;

/** Throws an Error saying what is wrong with the block. */
export function parseVerdicts(report: string): Verdicts {
  const block = objectAt(parseJson(lastJsonBlock(report)), "the block");
  return {
    pages: listAt(block.pages, "pages", pageVerdictAt),
    wrongDocumentation: listAt(block.documentation, "documentation", wrongDocumentationAt),
  };
}

function lastJsonBlock(report: string): string {
  const lines = report.split("\n");
  const start = lines.findLastIndex((line) => BLOCK_START.test(line));
  if (start === -1) throw new Error("the report has no fenced json block with verdicts");
  const end = lines.findIndex((line, index) => index > start && BLOCK_END.test(line));
  if (end === -1) throw new Error("the last json block of the report is not closed");
  return lines.slice(start + 1, end).join("\n");
}

function parseJson(blockText: string): unknown {
  try {
    return JSON.parse(blockText);
  } catch (error) {
    throw new Error(`the last json block of the report is no valid JSON: ${(error as Error).message}`);
  }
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
function claimErrorAt(error: JsonObject, place: string): PageVerdict["errors"][number] {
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

function textAt(value: unknown, place: string): string {
  const isFilledText = typeof value === "string" && value.trim() !== "";
  if (!isFilledText) throw wrongValue(value, place, "a non-empty text");
  return value;
}

function choiceAt<Choice extends string>(value: unknown, place: string, choices: readonly Choice[]): Choice {
  const choice = choices.find((candidate) => candidate === value);
  if (choice === undefined) throw wrongValue(value, place, `one of ${choices.join(", ")}`);
  return choice;
}

function listAt<Entry>(value: unknown, place: string, entryAt: (entry: unknown, place: string) => Entry): Entry[] {
  if (!Array.isArray(value)) throw wrongValue(value, place, "a list");
  return value.map((entry, index) => entryAt(entry, `${place}[${index}]`));
}

function objectAt(value: unknown, place: string): JsonObject {
  const isObject = typeof value === "object" && value !== null && !Array.isArray(value);
  if (!isObject) throw wrongValue(value, place, "an object");
  return value as JsonObject;
}

const wrongValue = (value: unknown, place: string, expected: string): Error =>
  new Error(`${place} is ${JSON.stringify(value) ?? "missing"}, expected ${expected}`);
