// Operation group of `search` (capability `search`): finds the sessions whose conversation holds a query, newest
// session first, at most one match per session (its conversation's first matching text).
// - Searches what `transcript` shows of the active branch: the text of `user` and `assistant` items. An abandoned
//   branch, the session header and the engine's own records never match, since the conversation is read as the
//   transcript reads it (`readConversation`); a match's `item` is the id of the item holding the text
// - Reads Pi's session files through the catalogue (`Sessions.sessionsOnDisk`), so a terminal Pi's sessions are found
//   too. Nothing is indexed or kept in `stateDir`: each search scans the files again
// - `workspace` and `sessions` narrow the sessions before the scan, so `limit` counts matches among the wanted ones only
// - A session's file is parsed only when its raw text holds the query as JSON writes it (same case folding as the item
//   match, so this check never drops a match). The check runs `SCAN_CONCURRENCY` files at a time in newest-first order
//   and stops once `limit` sessions matched
// - Memory: a file is checked in windows of `SCAN_WINDOW_BYTES`, and the files that pass are parsed one after another,
//   so a search holds at most one whole file, however many there are. The runtime alone lets parsed files pile up to
//   over 1 GB before it frees them, so the search frees them itself (`freeParsedFiles`)
// - Files are parsed outside `Sessions.sessionFiles`: a search must not push the files of sessions in use out of it
// - A session running a turn here is read from its live conversation, which holds text its file may not hold yet
// - A file that vanishes after the listing (a deletion, a user removing it) is no match; every other read error rejects
//   the search
// - Matching is case-insensitive and literal; the query is trimmed, 2 to 200 characters, at most 50 matches, else
//   `invalid_input`
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `SEARCH_METHODS`.
import { open, type FileHandle } from "node:fs/promises";

import { EngineError, type SearchMatch, type SessionId, type TranscriptItem } from "harness-bridge";

import type { CatalogueEntry } from "../catalogue";
import { readFileUnlessMissing } from "../files";
import { activeBranch, parseSessionFile, type PiEntry } from "../sessionFile";
import { readConversation } from "../transcriptItems";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";
import { validLimit } from "../../values";

/** The service method of the `Engine` operation of the same name. */
export const SEARCH_METHODS = {
  search: "sessions.search",
} as const;

export type SearchInput = { query: string; workspace?: string; sessions?: SessionId[]; limit?: number };

const QUERY_MIN_LENGTH = 2;
const QUERY_MAX_LENGTH = 200;
const MAX_MATCHES = 50;
/** Characters a snippet shows on each side of the match. */
const SNIPPET_CONTEXT_LENGTH = 60;
const ELLIPSIS = "…";
const SCAN_CONCURRENCY = 8;
/** The part of a file checked at once. */
export const SCAN_WINDOW_BYTES = 256 * 1024;
/** The most bytes UTF-8 takes for one UTF-16 code unit. */
const MAX_BYTES_PER_CODE_UNIT = 3;
/** The text of parsed files that may await collection: a collection blocks the service, so not one per small file. */
const MAX_UNFREED_CHARACTERS = 64 * 1024 * 1024;

/** Characters of the files parsed since `freeParsedFiles` last freed them, by all searches of this process. */
let unfreedCharacters = 0;

const search: OperationGroup = {
  capabilities: ["search"],
  methods: Object.values(SEARCH_METHODS),
  register: ({ service, sessions }) => {
    service.registerMethod(SEARCH_METHODS.search, (input: SearchInput) => searchSessions(sessions, input));
  },
};

export default search;

/** How one query is looked for: in a session file's raw JSON, where it takes at most `maxBytesInFile`, and in a text. */
type QueryPatterns = { inFile: RegExp; maxBytesInFile: number; inText: RegExp };

async function searchSessions(sessions: Sessions, input: SearchInput): Promise<SearchMatch[]> {
  const patterns = patternsOf(validQuery(input.query));
  const limit = Math.min(validLimit(input.limit) ?? MAX_MATCHES, MAX_MATCHES);
  const candidates = await wantedSessionsNewestFirst(sessions, input);
  const windows = Array.from({ length: SCAN_CONCURRENCY }, () => Buffer.allocUnsafe(SCAN_WINDOW_BYTES));
  const matches: SearchMatch[] = [];
  for (let start = 0; start < candidates.length; start += SCAN_CONCURRENCY) {
    const batch = candidates.slice(start, start + SCAN_CONCURRENCY);
    const canMatch = await Promise.all(
      batch.map((session, index) => canSessionMatch(sessions, session, patterns, windows[index]!)),
    );
    for (const session of batch.filter((_, index) => canMatch[index])) {
      const match = await firstMatchIn(sessions, session, patterns);
      freeParsedFiles();
      if (match !== null) matches.push(match);
      if (matches.length === limit) return matches;
    }
  }
  return matches;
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
  const queryAsJsonWritesIt = JSON.stringify(query).slice(1, -1);
  return {
    inFile: new RegExp(escapeRegExp(queryAsJsonWritesIt), "iu"),
    // Counted in code units, which case folding keeps, not in the query's bytes: `k` also finds the 3-byte Kelvin sign.
    maxBytesInFile: queryAsJsonWritesIt.length * MAX_BYTES_PER_CODE_UNIT,
    inText: new RegExp(escapeRegExp(query), "iu"),
  };
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Whether the session's conversation may hold the query; `window` is overwritten. */
async function canSessionMatch(
  sessions: Sessions,
  session: CatalogueEntry,
  patterns: QueryPatterns,
  window: Buffer,
): Promise<boolean> {
  if (isRunningHere(sessions, session)) return true;
  try {
    await using file = await open(session.file, "r");
    return await isQueryInFile(file, patterns, window);
  } catch (error) {
    const isFileGone = (error as NodeJS.ErrnoException).code === "ENOENT";
    if (isFileGone) return false;
    throw error;
  }
}

/**
 * Whether the file's raw text holds the query, read window by window into `window`.
 * - Windows overlap by the most bytes the query takes, so one of them holds every occurrence whole
 * - A character cut at a window's edge decodes to replacement characters and leaves its neighbours as they are
 */
async function isQueryInFile(file: FileHandle, patterns: QueryPatterns, window: Buffer): Promise<boolean> {
  for (let start = 0; ; start += window.length - patterns.maxBytesInFile) {
    const { bytesRead } = await file.read(window, 0, window.length, start);
    if (patterns.inFile.test(window.toString("utf8", 0, bytesRead))) return true;
    if (bytesRead < window.length) return false;
  }
}

async function firstMatchIn(
  sessions: Sessions,
  session: CatalogueEntry,
  patterns: QueryPatterns,
): Promise<SearchMatch | null> {
  const items = isRunningHere(sessions, session)
    ? (await sessions.conversationOf(session.id)).items
    : await storedItemsToSearch(session, patterns);
  for (const item of items) {
    for (const text of searchableTextsOf(item)) {
      const found = patterns.inText.exec(text);
      if (found === null) continue;
      return { session: session.id, snippet: snippetAround(text, found.index, found[0].length), item: item.id };
    }
  }
  return null;
}

/** The items of the session's file; none when no message of its active branch holds the query or the file is gone. */
async function storedItemsToSearch(
  session: CatalogueEntry,
  patterns: QueryPatterns,
): Promise<readonly TranscriptItem[]> {
  const content = await readFileUnlessMissing(session.file);
  if (content === undefined) return [];
  unfreedCharacters += content.length;
  const branch = activeBranch(parseSessionFile(content).entries);
  // Most files hold the query in a tool's output only, and building the items costs more than parsing the file.
  const isQueryInMessages = branch.some((entry) => messageTextsOf(entry).some((text) => patterns.inText.test(text)));
  return isQueryInMessages ? readConversation(session.id, branch).items : [];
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

function searchableTextsOf(item: TranscriptItem): string[] {
  if (item.type === "assistant") return [item.text];
  if (item.type !== "user") return [];
  return item.content.flatMap((part) => (part.type === "text" ? [part.text] : []));
}

function snippetAround(text: string, matchStart: number, matchLength: number): string {
  const start = Math.max(0, matchStart - SNIPPET_CONTEXT_LENGTH);
  const end = Math.min(text.length, matchStart + matchLength + SNIPPET_CONTEXT_LENGTH);
  const prefix = start > 0 ? ELLIPSIS : "";
  const suffix = end < text.length ? ELLIPSIS : "";
  return `${prefix}${text.slice(start, end)}${suffix}`;
}
