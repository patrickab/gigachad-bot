// Operation group of `search` (capability `search`): finds the sessions whose conversation holds a query, newest
// session first, at most one match per session (its conversation's first matching text).
// - Searches what `transcript` shows of the active branch: the text of `user` and `assistant` items. An abandoned
//   branch, the session header and the engine's own records never match, since the conversation is read as the
//   transcript reads it (`readConversation`); a match's `item` is the id of the item holding the text
// - Reads Pi's session files through the catalogue (`Sessions.sessionsOnDisk`), so a terminal Pi's sessions are found
//   too. Nothing is indexed or kept in `stateDir`: each search scans the files again. In memory it keeps the texts of the
//   files parsed last, so a query typed letter by letter parses each file once
// - `workspace` and `sessions` narrow the sessions before the scan, so `limit` counts matches among the wanted ones only
// - Parsing files blocks the service, which streams every running turn, so ripgrep (`rg`, on the service's PATH) does the
//   scan: it answers the message lines that hold the query as JSON writes it. A file is parsed only when the text of one of
//   those messages holds it. A missing or failing `rg` rejects the search (`unavailable`)
// - The files are scanned in growing batches, newest first, until enough sessions match
// - `rg` must never drop a file the item match would find: it gets each file by name (so hidden and ignored folders
//   count), reads binary-looking ones as text, ignores the user's config and takes the query literally
// - Known gap: `rg` 16.0.0 folds no case for 56 letters Unicode 16 and 17 added (U+A7CE to U+A7D5 in part, U+16EA0 to
//   U+16ED3), so a query holding one misses a file that holds it in the other case only
// - Memory: the files that pass are parsed one after another, so a search holds at most one whole file, however many
//   there are. The runtime alone lets parsed files pile up to over 1 GB before it frees them, so the search frees them
//   itself (`freeParsedFiles`)
// - Files are parsed outside `Sessions.sessionFiles`: a search must not push the files of sessions in use out of it
// - A session running a turn here is read from its live conversation, which holds text its file may not hold yet
// - A file that vanishes after the listing (a deletion, a user removing it) is no match; every other read error rejects
//   the search. `rg` exits with an error for a vanished file too, so its error lines are told apart (`isOnlyMissingFiles`)
// - Matching is case-insensitive and literal; the query is trimmed, 2 to 200 characters, at most 50 matches, else
//   `invalid_input`
// - Each search gives one performance record per phase (`SearchPhase`), all batches summed; they hold counts, never the
//   query or a file's name
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `SEARCH_METHODS`.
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
/** Characters a snippet shows on each side of the match. */
const SNIPPET_CONTEXT_LENGTH = 60;
const ELLIPSIS = "…";
/** Files of the first `rg` run: most searches end in it. Each further run takes several times as many. */
const FIRST_RUN_FILES = 100;
const RUN_GROWTH = 4;
/** Keeps the arguments of one `rg` run well below the system's limit on their total size. */
const MAX_RUN_FILES = 1000;
/** What the line of a user or assistant message holds; inside a text the quotes would be escaped. */
const MESSAGE_ROLE = String.raw`"role":\s*"(?:user|assistant)"`;
/** Any bytes of one line, also those that are no UTF-8. */
const REST_OF_LINE = String.raw`(?-u:[^\n])*`;
/** The exit codes of `rg`: files matched, none did, something failed. */
const RG_NO_MATCH = 1;
const RG_FAILED = 2;
const execFileAsync = promisify(execFile);
/** The text of parsed files that may await collection: a collection blocks the service, so not one per small file. */
const MAX_UNFREED_CHARACTERS = 64 * 1024 * 1024;

/** Characters of the files parsed since `freeParsedFiles` last freed them, by all searches of this process. */
let unfreedCharacters = 0;

/** A text a search looks in, and the id of the transcript item holding it. */
type SearchableText = { item: string; text: string };
/** `version` tells the file as it was read from any later state of it. */
type KeptTexts = { version: string; texts: readonly SearchableText[] };

/** The texts of the files parsed last, least recently used first, by all searches of this process. */
const textsByFile = new Map<string, KeptTexts>();
let keptCharacters = 0;
/** Room for what a common word finds: typing it further parses none of these files again. */
const MAX_KEPT_CHARACTERS = 32 * 1024 * 1024;

const search: OperationGroup = {
  ...OPERATIONS.search,
  register: ({ service, sessions }) => {
    service.registerMethod(SEARCH_METHODS.search, (input) => searchSessions(sessions, input));
  },
};

export default search;

/** How one query is looked for: in the line of a session file, in `rg`'s syntax, and in a text. */
type QueryPatterns = { inLine: string; inText: RegExp };

/** Adds up the time a search spends in one of its phases, which alternate from batch to batch. */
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

/** The matches among `candidates`, in their order, up to `limit`. */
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
      const filesToParse = await scan.time(() => filesWithMessage(patterns, files));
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
  const inLine = `${MESSAGE_ROLE}${REST_OF_LINE}${asJson}|${asJson}${REST_OF_LINE}${MESSAGE_ROLE}`;
  return { inLine, inText: new RegExp(escapeRegExp(query), "iu") };
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** The files among `files` with a user or assistant message, on whichever branch, whose text holds the query. */
async function filesWithMessage({ inLine, inText }: QueryPatterns, files: string[]): Promise<Set<string>> {
  const holding = new Set<string>();
  // Without files `rg` would search the working directory instead
  if (files.length === 0) return holding;
  for (const outputLine of (await rgOutput(inLine, files)).split("\n")) {
    const fileEnd = outputLine.indexOf("\0");
    const file = outputLine.slice(0, Math.max(fileEnd, 0));
    if (file === "" || holding.has(file)) continue;
    const texts = parseEntries(outputLine.slice(fileEnd + 1)).flatMap(messageTextsOf);
    if (texts.some((text) => inText.test(text))) holding.add(file);
  }
  return holding;
}

/** The lines `rg` found `pattern` in, each after the name of its file and a NUL. */
async function rgOutput(pattern: string, files: string[]): Promise<string> {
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
    if (code === RG_NO_MATCH || (code === RG_FAILED && isOnlyMissingFiles(stderr))) return stdout;
    throw new EngineError("unavailable", `Search needs ripgrep (rg), which failed: ${stderr.trim() || message}`);
  }
}

/** Whether every error `rg` reports is a file that does not exist (`ENOENT`, os error 2). */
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
    const found = patterns.inText.exec(text);
    if (found !== null) return { session: session.id, snippet: snippetAround(text, found.index, found[0].length), item };
  }
  return null;
}

/** The texts of the session's file; none when the file is gone. */
async function storedTexts(session: CatalogueEntry): Promise<readonly SearchableText[]> {
  const stats = await stat(session.file).catch(unlessMissing);
  if (stats === undefined) return [];
  const version = `${stats.ino}:${stats.size}:${stats.mtimeMs}`;
  const kept = textsByFile.get(session.file);
  if (kept?.version === version) {
    textsByFile.delete(session.file);
    textsByFile.set(session.file, kept);
    return kept.texts;
  }
  const content = await readFileUnlessMissing(session.file);
  if (content === undefined) return [];
  unfreedCharacters += content.length;
  const texts = searchableTextsOf(readConversation(session.id, activeBranch(parseSessionFile(content).entries)).items);
  keepTexts(session.file, { version, texts });
  return texts;
}

/** Keeps the texts, and drops those used longest ago beyond `MAX_KEPT_CHARACTERS`. */
function keepTexts(file: string, kept: KeptTexts): void {
  forgetTexts(file);
  textsByFile.set(file, kept);
  keptCharacters += lengthOf(kept.texts);
  for (const oldestFile of textsByFile.keys()) {
    if (keptCharacters <= MAX_KEPT_CHARACTERS) return;
    forgetTexts(oldestFile);
  }
}

function forgetTexts(file: string): void {
  keptCharacters -= lengthOf(textsByFile.get(file)?.texts ?? []);
  textsByFile.delete(file);
}

function lengthOf(texts: readonly SearchableText[]): number {
  return texts.reduce((length, { text }) => length + text.length, 0);
}

function unlessMissing(error: NodeJS.ErrnoException): undefined {
  if (error.code !== "ENOENT") throw error;
}

/** Collects the parsed files, which nothing holds any more, once they are many or large. */
function freeParsedFiles(): void {
  if (unfreedCharacters <= MAX_UNFREED_CHARACTERS) return;
  Bun.gc(true);
  unfreedCharacters = 0;
}

function isRunningHere(sessions: Sessions, session: CatalogueEntry): boolean {
  return sessions.runningTurnOf(session.id) !== undefined;
}

/** The texts of a user or assistant message, which hold every text `searchableTextsOf` its items gives. */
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
