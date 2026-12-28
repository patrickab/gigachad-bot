// Finds the sessions whose current conversation holds a query in a user or assistant text, literally and ignoring case.
// Newest session first, one match per session (its first), at most 50. Rejects `invalid_input` for a query not of 2 to
// 200 characters after trimming, and `unavailable` when `rg` cannot be run.
import { execFile, type ExecFileException } from "node:child_process";
import { stat } from "node:fs/promises";
import { promisify } from "node:util";

import { EngineError, type SearchMatch, type TranscriptItem } from "harness-bridge";
import { record, type Outcome } from "perf";

import type { CatalogueEntry } from "../catalogue";
import { readFileUnlessMissing } from "../files";
import { activeBranch, parseEntries, parseSessionFile, type PiEntry } from "../sessionFile";
import { readConversation } from "../transcriptItems";
import { OPERATIONS, SEARCH_METHODS, type SearchInput } from "../wire/operations";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";
import { validLimit } from "../../values";

const QUERY_MIN_LENGTH = 2;
const QUERY_MAX_LENGTH = 200;
const MAX_MATCHES = 50;
const SNIPPET_CONTEXT_LENGTH = 60;
const ELLIPSIS = "…";
const FIRST_RUN_FILES = 100;
const RUN_GROWTH = 4;
// Keeps the arguments of one `rg` run well below the system's limit
const MAX_RUN_FILES = 1000;
// Matches a message's role only: inside a text the quotes are escaped
const MESSAGE_ROLE = String.raw`"role":\s*"(?:user|assistant)"`;
// Also bytes that are no UTF-8
const REST_OF_LINE = String.raw`(?-u:[^\n])*`;
const RG_NO_MATCH = 1;
const RG_FAILED = 2;
const execFileAsync = promisify(execFile);
// A collection blocks the service, so there is not one per small file
const MAX_UNFREED_CHARACTERS = 64 * 1024 * 1024;

let unfreedCharacters = 0;

type SearchableText = { item: string; text: string };
type KeptTexts = { version: string; texts: readonly SearchableText[] };

// Least recently used first
const recentTextsByFile = new Map<string, KeptTexts>();
let keptCharacters = 0;
const MAX_KEPT_CHARACTERS = 32 * 1024 * 1024;

const search: OperationGroup = {
  ...OPERATIONS.search,
  register: ({ service, sessions }) => {
    service.registerMethod(SEARCH_METHODS.search, (input) => searchSessions(sessions, input));
  },
};

export default search;

type QueryPatterns = { rgPattern: string; textPattern: RegExp };

/** Sums the time of a phase over all batches and records it once. */
class SearchPhase {
  private ms = 0;
  private outcome: Outcome = "ok";

  constructor(private readonly name: "list" | "scan" | "parse") {}

  async time<Result>(run: () => Promise<Result>): Promise<Result> {
    const startedAt = performance.now();
    try {
      return await run();
    } catch (error) {
      this.outcome = "error";
      throw error;
    } finally {
      this.ms += performance.now() - startedAt;
    }
  }

  record(counts: Record<string, number>): void {
    record({ area: "search", name: this.name, ms: this.ms, outcome: this.outcome, detail: counts });
  }
}

async function searchSessions(sessions: Sessions, input: SearchInput): Promise<SearchMatch[]> {
  const patterns = patternsOf(validQuery(input.query));
  const limit = Math.min(validLimit(input.limit) ?? MAX_MATCHES, MAX_MATCHES);
  const candidates = await listedCandidates(sessions, input);
  return matchesAmong(sessions, candidates, patterns, limit);
}

async function listedCandidates(sessions: Sessions, input: SearchInput): Promise<CatalogueEntry[]> {
  const list = new SearchPhase("list");
  let candidates: CatalogueEntry[] = [];
  try {
    candidates = await list.time(() => wantedSessionsNewestFirst(sessions, input));
    return candidates;
  } finally {
    list.record({ sessions: candidates.length });
  }
}

async function matchesAmong(
  sessions: Sessions,
  candidates: CatalogueEntry[],
  patterns: QueryPatterns,
  limit: number,
): Promise<SearchMatch[]> {
  const scan = new SearchPhase("scan");
  const parse = new SearchPhase("parse");
  let scannedFiles = 0;
  let parsedSessions = 0;
  // Asked once: a turn that ends while `rg` runs must not drop its session.
  const running = new Set(candidates.filter((session) => isRunningHere(sessions, session)));
  const matches: SearchMatch[] = [];
  try {
    for (const batch of batchesOf(candidates)) {
      const files = batch.filter((session) => !running.has(session)).map((session) => session.file);
      scannedFiles += files.length;
      const filesToParse = await scan.time(() => filesWithMatchingMessage(patterns, files));
      for (const session of batch) {
        if (!running.has(session) && !filesToParse.has(session.file)) continue;
        parsedSessions++;
        const match = await parse.time(async () => {
          const found = await firstMatchIn(sessions, session, patterns);
          freeParsedFiles();
          return found;
        });
        if (match !== null) matches.push(match);
        if (matches.length === limit) return matches;
      }
    }
    return matches;
  } finally {
    scan.record({ files: scannedFiles });
    parse.record({ sessions: parsedSessions, matches: matches.length });
  }
}

function batchesOf(sessions: CatalogueEntry[]): CatalogueEntry[][] {
  const batches: CatalogueEntry[][] = [];
  let size = FIRST_RUN_FILES;
  for (let start = 0; start < sessions.length; ) {
    batches.push(sessions.slice(start, start + size));
    start += size;
    size = Math.min(size * RUN_GROWTH, MAX_RUN_FILES);
  }
  return batches;
}

async function wantedSessionsNewestFirst(sessions: Sessions, input: SearchInput): Promise<CatalogueEntry[]> {
  const wantedIds = input.sessions && new Set(input.sessions);
  const isWanted = (session: CatalogueEntry) =>
    (input.workspace === undefined || session.workspace === input.workspace) &&
    (wantedIds === undefined || wantedIds.has(session.id));
  const all = await sessions.sessionsOnDisk();
  return all.filter(isWanted).sort((left, right) => right.updatedAt.localeCompare(left.updatedAt));
}

function validQuery(query: string): string {
  const trimmedQuery = query.trim();
  const isLengthAccepted = trimmedQuery.length >= QUERY_MIN_LENGTH && trimmedQuery.length <= QUERY_MAX_LENGTH;
  if (!isLengthAccepted) {
    throw new EngineError(
      "invalid_input",
      `A search query must be ${QUERY_MIN_LENGTH} to ${QUERY_MAX_LENGTH} characters, got ${trimmedQuery.length}`,
    );
  }
  return trimmedQuery;
}

function patternsOf(query: string): QueryPatterns {
  const asJson = escapeRegExp(JSON.stringify(query).slice(1, -1));
  const rgPattern = `${MESSAGE_ROLE}${REST_OF_LINE}${asJson}|${asJson}${REST_OF_LINE}${MESSAGE_ROLE}`;
  return { rgPattern, textPattern: new RegExp(escapeRegExp(query), "iu") };
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

async function filesWithMatchingMessage({ rgPattern, textPattern }: QueryPatterns, files: string[]): Promise<Set<string>> {
  const holding = new Set<string>();
  // Without files `rg` would search the working directory instead
  if (files.length === 0) return holding;
  for (const outputLine of (await rgOutput(rgPattern, files)).split("\n")) {
    const fileEnd = outputLine.indexOf("\0");
    const file = outputLine.slice(0, Math.max(fileEnd, 0));
    if (file === "" || holding.has(file)) continue;
    const texts = parseEntries(outputLine.slice(fileEnd + 1)).flatMap(messageTextsOf);
    if (texts.some((text) => textPattern.test(text))) holding.add(file);
  }
  return holding;
}

/** The matching lines, each after its file's name and a NUL. */
async function rgOutput(pattern: string, files: string[]): Promise<string> {
  // `rg` must not drop a file the text match would find. It folds no case for some letters of Unicode 16 and 17
  const options = [
    "--no-config", "--with-filename", "--null", "--no-heading", "--no-line-number", "--color=never", "--text", "--ignore-case",
  ];
  try {
    // At most the messages of one batch of files, which are far smaller than the files
    const limits = { encoding: "utf8" as const, env: process.env, maxBuffer: Infinity };
    const { stdout } = await execFileAsync("rg", [...options, "--", pattern, ...files], limits);
    return stdout;
  } catch (error) {
    const { code, stdout = "", stderr = "", message } = error as ExecFileException & { stdout?: string; stderr?: string };
    // `rg` also fails for a file that vanished after the listing, which is no match
    if (code === RG_NO_MATCH || (code === RG_FAILED && isOnlyMissingFiles(stderr))) return stdout;
    throw new EngineError("unavailable", `Search needs ripgrep (rg), which failed: ${stderr.trim() || message}`);
  }
}

function isOnlyMissingFiles(stderr: string): boolean {
  const errorLines = stderr.split("\n").filter(Boolean);
  return errorLines.length > 0 && errorLines.every((line) => line.endsWith("(os error 2)"));
}

async function firstMatchIn(
  sessions: Sessions,
  session: CatalogueEntry,
  patterns: QueryPatterns,
): Promise<SearchMatch | null> {
  const texts = isRunningHere(sessions, session)
    ? searchableTextsOf((await sessions.conversationOf(session.id)).items)
    : await storedTexts(session);
  for (const { item, text } of texts) {
    const found = patterns.textPattern.exec(text);
    if (found !== null) return { session: session.id, snippet: snippetAround(text, found.index, found[0].length), item };
  }
  return null;
}

async function storedTexts(session: CatalogueEntry): Promise<readonly SearchableText[]> {
  const stats = await stat(session.file).catch(unlessMissing);
  if (stats === undefined) return [];
  const version = `${stats.ino}:${stats.size}:${stats.mtimeMs}`;
  const kept = recentTextsByFile.get(session.file);
  if (kept?.version === version) {
    recentTextsByFile.delete(session.file);
    recentTextsByFile.set(session.file, kept);
    return kept.texts;
  }
  const content = await readFileUnlessMissing(session.file);
  if (content === undefined) return [];
  unfreedCharacters += content.length;
  // Not through `Sessions.sessionFiles`: a search must not evict the files of sessions in use
  const texts = searchableTextsOf(readConversation(session.id, activeBranch(parseSessionFile(content).entries)).items);
  keepTexts(session.file, { version, texts });
  return texts;
}

function keepTexts(file: string, kept: KeptTexts): void {
  forgetTexts(file);
  recentTextsByFile.set(file, kept);
  keptCharacters += lengthOf(kept.texts);
  for (const oldestFile of recentTextsByFile.keys()) {
    if (keptCharacters <= MAX_KEPT_CHARACTERS) return;
    forgetTexts(oldestFile);
  }
}

function forgetTexts(file: string): void {
  keptCharacters -= lengthOf(recentTextsByFile.get(file)?.texts ?? []);
  recentTextsByFile.delete(file);
}

function lengthOf(texts: readonly SearchableText[]): number {
  return texts.reduce((length, { text }) => length + text.length, 0);
}

function unlessMissing(error: NodeJS.ErrnoException): undefined {
  if (error.code !== "ENOENT") throw error;
}

// Bun would let parsed files pile up to over 1 GB before collecting them
function freeParsedFiles(): void {
  if (unfreedCharacters <= MAX_UNFREED_CHARACTERS) return;
  Bun.gc(true);
  unfreedCharacters = 0;
}

function isRunningHere(sessions: Sessions, session: CatalogueEntry): boolean {
  return sessions.runningTurnOf(session.id) !== undefined;
}

// Must give every text `searchableTextsOf` gives, or a match is missed
function messageTextsOf(entry: PiEntry): string[] {
  if (entry.type !== "message") return [];
  const { message } = entry;
  if (message.role !== "user" && message.role !== "assistant") return [];
  if (typeof message.content === "string") return [message.content];
  return message.content.flatMap((block) => (block.type === "text" ? [block.text] : []));
}

function searchableTextsOf(items: readonly TranscriptItem[]): SearchableText[] {
  return items.flatMap((item) => {
    if (item.type === "assistant") return [{ item: item.id, text: item.text }];
    if (item.type !== "user") return [];
    return item.content.flatMap((part) => (part.type === "text" ? [{ item: item.id, text: part.text }] : []));
  });
}

function snippetAround(text: string, matchStart: number, matchLength: number): string {
  const start = Math.max(0, matchStart - SNIPPET_CONTEXT_LENGTH);
  const end = Math.min(text.length, matchStart + matchLength + SNIPPET_CONTEXT_LENGTH);
  const prefix = start > 0 ? ELLIPSIS : "";
  const suffix = end < text.length ? ELLIPSIS : "";
  return `${prefix}${text.slice(start, end)}${suffix}`;
}
