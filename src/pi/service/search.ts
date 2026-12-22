// Operation group of `search` (capability `search`): finds the sessions whose conversation holds a query, newest
// session first, at most one match per session (its conversation's first matching text).
// - Searches what `transcript` shows of the active branch: the text of `user` and `assistant` items. An abandoned
//   branch, the session header and the engine's own records never match, since the conversation is read through
//   `Sessions.conversationOf` (the transcript's own reading); a match's `item` is the id of the item holding the text
// - Reads Pi's session files through the catalogue (`Sessions.sessionsOnDisk`), so a terminal Pi's sessions are found
//   too. Nothing is indexed or kept in `stateDir`: each search scans the files again
// - Cost: a session's file is parsed only when its raw text holds the query as JSON writes it (same case folding as
//   the item match, so this check never drops a match); every other file costs one read and one regex scan, run
//   `READ_CONCURRENCY` files at a time in newest-first order, stopping once `limit` sessions matched. Measured on
//   4135 real files (2.3 GB): about 2.5 s for a query nothing holds. A session running a turn here is read from its
//   live conversation, which holds text its file may not hold yet
// - A file that vanishes between the listing and its read (a deletion, a user removing it) is no match; every other
//   read error rejects the search
// - Matching is case-insensitive and literal; the query is trimmed, 2 to 200 characters, at most 50 matches (the t3
//   adapter's limits), else `invalid_input`
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `SEARCH_METHODS`.
import { readFile } from "node:fs/promises";

import { EngineError, type SearchMatch, type TranscriptItem } from "harness-bridge";

import type { CatalogueEntry } from "../catalogue";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";

/** The service method of the `Engine` operation of the same name. */
export const SEARCH_METHODS = {
  search: "sessions.search",
} as const;

export type SearchInput = { query: string; workspace?: string; limit?: number };

const QUERY_MIN_LENGTH = 2;
const QUERY_MAX_LENGTH = 200;
const MAX_MATCHES = 50;
/** Characters a snippet shows on each side of the match. */
const SNIPPET_CONTEXT_LENGTH = 60;
const ELLIPSIS = "…";
const READ_CONCURRENCY = 8;

const search: OperationGroup = {
  capabilities: ["search"],
  methods: Object.values(SEARCH_METHODS),
  register: ({ service, sessions }) => {
    service.registerMethod(SEARCH_METHODS.search, (input: SearchInput) => searchSessions(sessions, input));
  },
};

export default search;

/** How one query is looked for: in a session file's raw JSON and in an item's text. */
type QueryPatterns = { inFile: RegExp; inText: RegExp };

async function searchSessions(sessions: Sessions, input: SearchInput): Promise<SearchMatch[]> {
  const patterns = patternsOf(validQuery(input.query));
  const limit = validLimit(input.limit);
  const candidates = await sessionsNewestFirst(sessions, input.workspace);
  const matches: SearchMatch[] = [];
  for (let start = 0; start < candidates.length && matches.length < limit; start += READ_CONCURRENCY) {
    const batch = candidates.slice(start, start + READ_CONCURRENCY);
    const batchMatches = await Promise.all(batch.map((session) => firstMatchIn(sessions, session, patterns)));
    matches.push(...batchMatches.filter((match): match is SearchMatch => match !== null));
  }
  return matches.slice(0, limit);
}

async function sessionsNewestFirst(sessions: Sessions, workspace: string | undefined): Promise<CatalogueEntry[]> {
  const all = await sessions.sessionsOnDisk();
  const inWorkspace = all.filter((session) => workspace === undefined || session.workspace === workspace);
  return inWorkspace.sort((left, right) => right.updatedAt.localeCompare(left.updatedAt));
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

function validLimit(limit: number | undefined): number {
  if (limit === undefined) return MAX_MATCHES;
  const isPositiveInteger = Number.isInteger(limit) && limit > 0;
  if (!isPositiveInteger) throw new EngineError("invalid_input", `The limit must be a positive integer, got ${limit}`);
  return Math.min(limit, MAX_MATCHES);
}

function patternsOf(query: string): QueryPatterns {
  const queryAsJsonWritesIt = JSON.stringify(query).slice(1, -1);
  return {
    inFile: new RegExp(escapeRegExp(queryAsJsonWritesIt), "iu"),
    inText: new RegExp(escapeRegExp(query), "iu"),
  };
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

async function firstMatchIn(
  sessions: Sessions,
  session: CatalogueEntry,
  patterns: QueryPatterns,
): Promise<SearchMatch | null> {
  const isRunningHere = sessions.runningTurnOf(session.id) !== undefined;
  if (!isRunningHere) {
    const rawText = await readFileUnlessMissing(session.file);
    if (rawText === null || !patterns.inFile.test(rawText)) return null;
  }
  const conversation = await sessions.conversationOf(session.id);
  for (const item of conversation.items) {
    for (const text of searchableTextsOf(item)) {
      const found = patterns.inText.exec(text);
      if (found === null) continue;
      return { session: session.id, snippet: snippetAround(text, found.index, found[0].length), item: item.id };
    }
  }
  return null;
}

/** The file's text; `null` when the file is gone, e.g. deleted between the listing and the read. */
async function readFileUnlessMissing(file: string): Promise<string | null> {
  try {
    return await readFile(file, "utf8");
  } catch (error) {
    const isMissing = (error as NodeJS.ErrnoException).code === "ENOENT";
    if (isMissing) return null;
    throw error;
  }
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
