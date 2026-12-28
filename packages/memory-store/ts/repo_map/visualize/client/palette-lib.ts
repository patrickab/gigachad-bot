/**
 * Ranks the search index's entries for a query and marks what matched. Every word of the query must match; a match in
 * the name ranks before the rest of the path, the summary and the page text. Case and the separators of paths are ignored.
 */
import type { FileState } from "../../index.ts";
import { escapeHtml } from "../client-lib.ts";
import type { SearchEntry } from "../types.ts";

/** Half-open, in code units. */
export interface TextRange {
  start: number;
  end: number;
}

export interface MarkedText {
  text: string;
  /** Sorted and without overlap. */
  marks: TextRange[];
}

export interface SearchResult {
  id: string;
  /** Where the node's name begins in `id`; a directory's name ends before its trailing "/". */
  nameStart: number;
  /** Ranges of `id`, sorted and without overlap. */
  pathMarks: TextRange[];
  /** The line of page text a word matched only in, else the summary. */
  detail: MarkedText | null;
}

/** An entry with what every query compares, so that it is computed once. */
export interface PreparedEntry {
  entry: SearchEntry;
  nameStart: number;
  /** The folded id without separators. */
  compactPath: string;
  /** The index in `id` of each character of `compactPath`. */
  compactToIdIndex: number[];
  compactNameStart: number;
  foldedSummary: string | null;
  foldedText: string;
}

const MatchClass = { name: 0, path: 1, summary: 2, text: 3 } as const;
type MatchClass = (typeof MatchClass)[keyof typeof MatchClass];

interface WordMatch {
  matchClass: MatchClass;
  /** In the id (name: from the name's start), the summary or the text. */
  position: number;
  skippedCount: number;
  /** The matched range of `compactPath`; null for a match in the summary or text. */
  compactRange: TextRange | null;
}

interface Candidate {
  prepared: PreparedEntry;
  matches: WordMatch[];
  classSum: number;
  skippedSum: number;
  positionSum: number;
}

const PATH_SEPARATORS = new Set(["/", ".", "_", "-"]);
const CONTEXT_BEFORE_MATCH_LENGTH = 40;
const ELLIPSIS = "…";

export function prepareSearch(entries: readonly SearchEntry[]): PreparedEntry[] {
  return entries.map(prepareEntry);
}

/** Best first; none for a query without words. */
export function rankEntries(prepared: readonly PreparedEntry[], query: string, limit = Number.POSITIVE_INFINITY): SearchResult[] {
  const words = queryWords(query);
  if (words.length === 0) return [];
  const candidates: Candidate[] = [];
  for (const preparedEntry of prepared) {
    const candidate = matchEntry(preparedEntry, words);
    if (candidate !== null) candidates.push(candidate);
  }
  candidates.sort(compareCandidates);
  return candidates.slice(0, limit).map((candidate) => searchResult(candidate, words));
}

function prepareEntry(entry: SearchEntry): PreparedEntry {
  const nameStart = nameStartOf(entry.id);
  const foldedId = foldCase(entry.id);
  let compactPath = "";
  const compactToIdIndex: number[] = [];
  let compactNameStart = 0;
  for (let index = 0; index < foldedId.length; index += 1) {
    if (index === nameStart) compactNameStart = compactPath.length;
    const character = foldedId[index] as string;
    if (PATH_SEPARATORS.has(character)) continue;
    compactPath += character;
    compactToIdIndex.push(index);
  }
  if (nameStart >= foldedId.length) compactNameStart = compactPath.length;
  const foldedSummary = entry.summary === null ? null : foldCase(entry.summary);
  return { entry, nameStart, compactPath, compactToIdIndex, compactNameStart, foldedSummary, foldedText: foldCase(entry.text) };
}

/** Where the name begins: after the last "/" that is not a directory's trailing one. */
function nameStartOf(id: string): number {
  const searchEnd = id.endsWith("/") ? id.length - 2 : id.length;
  return searchEnd < 0 ? 0 : id.lastIndexOf("/", searchEnd) + 1;
}

/** Lower case that keeps every code unit at its index, so ranges found in the folded text hold in the original. */
function foldCase(text: string): string {
  const lowered = text.toLowerCase();
  if (lowered.length === text.length) return lowered;
  return Array.from(text, (character) => {
    const loweredCharacter = character.toLowerCase();
    return loweredCharacter.length === character.length ? loweredCharacter : character;
  }).join("");
}

function withoutSeparators(word: string): string {
  return [...word].filter((character) => !PATH_SEPARATORS.has(character)).join("");
}

/** A word of separators only is no word. */
function queryWords(query: string): string[] {
  return foldCase(query)
    .split(/\s+/)
    .filter((word) => withoutSeparators(word) !== "");
}

function matchEntry(prepared: PreparedEntry, words: readonly string[]): Candidate | null {
  const matches: WordMatch[] = [];
  let classSum = 0;
  let skippedSum = 0;
  let positionSum = 0;
  for (const word of words) {
    const match = matchWord(prepared, word);
    if (match === null) return null;
    matches.push(match);
    classSum += match.matchClass;
    skippedSum += match.skippedCount;
    positionSum += match.position;
  }
  return { prepared, matches, classSum, skippedSum, positionSum };
}

function matchWord(prepared: PreparedEntry, word: string): WordMatch | null {
  const pathMatch = matchPath(prepared, withoutSeparators(word));
  if (pathMatch !== null) return pathMatch;
  const summaryPosition = prepared.foldedSummary?.indexOf(word) ?? -1;
  if (summaryPosition !== -1) return { matchClass: MatchClass.summary, position: summaryPosition, skippedCount: 0, compactRange: null };
  const textPosition = prepared.foldedText.indexOf(word);
  if (textPosition !== -1) return { matchClass: MatchClass.text, position: textPosition, skippedCount: 0, compactRange: null };
  return null;
}

/** A match in the name wins over an earlier one in the path. */
function matchPath(prepared: PreparedEntry, compactWord: string): WordMatch | null {
  const { compactPath, compactNameStart, compactToIdIndex, nameStart } = prepared;
  const lastStart = compactPath.lastIndexOf(compactWord);
  if (lastStart === -1) return null;
  const isInName = lastStart >= compactNameStart;
  const start = isInName ? compactPath.indexOf(compactWord, compactNameStart) : compactPath.indexOf(compactWord);
  const end = start + compactWord.length;
  const idStart = compactToIdIndex[start] as number;
  const idLast = compactToIdIndex[end - 1] as number;
  return {
    matchClass: isInName ? MatchClass.name : MatchClass.path,
    position: isInName ? idStart - nameStart : idStart,
    skippedCount: idLast - idStart + 1 - compactWord.length,
    compactRange: { start, end },
  };
}

function compareCandidates(first: Candidate, second: Candidate): number {
  return (
    first.classSum - second.classSum ||
    first.skippedSum - second.skippedSum ||
    first.positionSum - second.positionSum ||
    compareCodeUnits(first.prepared.entry.id, second.prepared.entry.id)
  );
}

function compareCodeUnits(first: string, second: string): number {
  if (first === second) return 0;
  return first < second ? -1 : 1;
}

function searchResult(candidate: Candidate, words: readonly string[]): SearchResult {
  const { prepared, matches } = candidate;
  const pathRanges = matches.flatMap((match) => (match.compactRange === null ? [] : idRanges(prepared, match.compactRange)));
  return {
    id: prepared.entry.id,
    nameStart: prepared.nameStart,
    pathMarks: mergeRanges(pathRanges),
    detail: detailOf(candidate, words),
  };
}

/** The id's ranges a compact range covers: one per run of characters without a skipped separator. */
function idRanges(prepared: PreparedEntry, compactRange: TextRange): TextRange[] {
  const ranges: TextRange[] = [];
  for (let compactIndex = compactRange.start; compactIndex < compactRange.end; compactIndex += 1) {
    const idIndex = prepared.compactToIdIndex[compactIndex] as number;
    const lastRange = ranges.at(-1);
    if (lastRange !== undefined && lastRange.end === idIndex) lastRange.end += 1;
    else ranges.push({ start: idIndex, end: idIndex + 1 });
  }
  return ranges;
}

function detailOf(candidate: Candidate, words: readonly string[]): MarkedText | null {
  const { entry, foldedSummary, foldedText } = candidate.prepared;
  const textMatch = candidate.matches.find((match) => match.matchClass === MatchClass.text);
  if (textMatch !== undefined) return markedText(textLineAround(entry.text, textMatch.position), words);
  if (entry.summary === null || foldedSummary === null) return null;
  return markedText({ text: entry.summary, foldedText: foldedSummary }, words);
}

interface TextSlice {
  text: string;
  foldedText: string;
}

/** The line holding `position`, cut before the match when the match lies far into it. */
function textLineAround(text: string, position: number): TextSlice {
  const lineStart = text.lastIndexOf("\n", position - 1) + 1;
  const newlineIndex = text.indexOf("\n", position);
  const lineEnd = newlineIndex === -1 ? text.length : newlineIndex;
  const isMatchFarIntoLine = position - lineStart > CONTEXT_BEFORE_MATCH_LENGTH;
  const sliceStart = isMatchFarIntoLine ? position - CONTEXT_BEFORE_MATCH_LENGTH : lineStart;
  const line = text.slice(sliceStart, lineEnd);
  const shownLine = isMatchFarIntoLine ? ELLIPSIS + line : line;
  return { text: shownLine, foldedText: foldCase(shownLine) };
}

function markedText(slice: TextSlice, words: readonly string[]): MarkedText {
  const ranges: TextRange[] = [];
  for (const word of words) {
    let start = slice.foldedText.indexOf(word);
    while (start !== -1) {
      ranges.push({ start, end: start + word.length });
      start = slice.foldedText.indexOf(word, start + word.length);
    }
  }
  return { text: slice.text, marks: mergeRanges(ranges) };
}

/** `state` is null for an id the graph does not hold. */
export function resultRowHtml(result: SearchResult, state: FileState | null, rowIndex: number, rowId: string): string {
  const kind = result.id.endsWith("/") ? "directory" : "file";
  const stateClass = state === null ? "" : ` state-${state}`;
  const directoryHtml = markedHtml(result.id, result.pathMarks, 0, result.nameStart);
  const nameHtml = markedHtml(result.id, result.pathMarks, result.nameStart, result.id.length);
  const detailHtml =
    result.detail === null
      ? ""
      : `<span class="pl-detail">${markedHtml(result.detail.text, result.detail.marks, 0, result.detail.text.length)}</span>`;
  return (
    `<div class="pl-row" role="option" id="${escapeHtml(rowId)}" data-index="${rowIndex}" aria-selected="false">` +
    `<span class="dot ${kind}${stateClass}"></span><span class="pl-body"><span class="pl-path">` +
    `<span class="pl-dir">${directoryHtml}</span><span class="pl-name">${nameHtml}</span></span>${detailHtml}</span></div>`
  );
}

/** `text[from, to)`, escaped. */
function markedHtml(text: string, marks: readonly TextRange[], from: number, to: number): string {
  let html = "";
  let cursor = from;
  for (const mark of marks) {
    const start = Math.max(mark.start, from);
    const end = Math.min(mark.end, to);
    if (start >= end) continue;
    html += `${escapeHtml(text.slice(cursor, start))}<mark>${escapeHtml(text.slice(start, end))}</mark>`;
    cursor = end;
  }
  return html + escapeHtml(text.slice(cursor, to));
}

function mergeRanges(ranges: readonly TextRange[]): TextRange[] {
  const sorted = [...ranges].sort((first, second) => first.start - second.start || first.end - second.end);
  const merged: TextRange[] = [];
  for (const range of sorted) {
    const lastRange = merged.at(-1);
    if (lastRange !== undefined && range.start <= lastRange.end) lastRange.end = Math.max(lastRange.end, range.end);
    else merged.push({ ...range });
  }
  return merged;
}
