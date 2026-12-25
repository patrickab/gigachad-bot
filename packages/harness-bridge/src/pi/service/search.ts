// Operation group of `search` (capability `search`): finds the sessions whose conversation holds a query, newest
// session first, at most one match per session (its conversation's first matching text).
// - Searches what `transcript` shows of the active branch: the text of `user` and `assistant` items. An abandoned
//   branch, the session header and the engine's own records never match, since the conversation is read as the
//   transcript reads it (`readConversation`); a match's `item` is the id of the item holding the text
// - Reads Pi's session files through the catalogue (`Sessions.sessionsOnDisk`), so a terminal Pi's sessions are found
//   too. Nothing is indexed or kept in `stateDir`: each search scans the files again
// - `workspace` and `sessions` narrow the sessions before the scan, so `limit` counts matches among the wanted ones only
// - A session's file is parsed only when its raw text holds the query as JSON writes it, which ripgrep (`rg`, on the
//   service's PATH) answers for all wanted files at once. A missing or failing `rg` rejects the search (`unavailable`)
// - `rg` must never drop a file the item match would find: it gets each file by name (so hidden and ignored folders
//   count), reads binary-looking ones as text, ignores the user's config and takes the query as a fixed string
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
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `SEARCH_METHODS`.
import { execFile, type ExecFileException } from "node:child_process";
import { promisify } from "node:util";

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
/** Keeps the arguments of one `rg` run well below the system's limit on their total size. */
const FILES_PER_RG_RUN = 1000;
/** The exit codes of `rg`: files matched, none did, something failed. */
const RG_NO_MATCH = 1;
const RG_FAILED = 2;
const execFileAsync = promisify(execFile);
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

/** How one query is looked for: in a session file's raw JSON, as a fixed string, and in a text. */
type QueryPatterns = { inFile: string; inText: RegExp };

async function searchSessions(sessions: Sessions, input: SearchInput): Promise<SearchMatch[]> {
  const patterns = patternsOf(validQuery(input.query));
  const limit = Math.min(validLimit(input.limit) ?? MAX_MATCHES, MAX_MATCHES);
  const candidates = await wantedSessionsNewestFirst(sessions, input);
  // Asked once: a turn that ends while `rg` runs must not drop its session.
  const running = new Set(candidates.filter((session) => isRunningHere(sessions, session)));
  const stored = candidates.filter((session) => !running.has(session));
  const filesHoldingQuery = await filesHolding(patterns.inFile, stored.map((session) => session.file));
  const matches: SearchMatch[] = [];
  for (const session of candidates) {
    if (!running.has(session) && !filesHoldingQuery.has(session.file)) continue;
    const match = await firstMatchIn(sessions, session, patterns);
    freeParsedFiles();
    if (match !== null) matches.push(match);
    if (matches.length === limit) break;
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
  return { inFile: JSON.stringify(query).slice(1, -1), inText: new RegExp(escapeRegExp(query), "iu") };
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** The files among `files` whose raw text holds `text`, in any letter case. */
async function filesHolding(text: string, files: string[]): Promise<Set<string>> {
  const holding = new Set<string>();
  // No run without files: `rg` would search the working directory instead.
  for (let start = 0; start < files.length; start += FILES_PER_RG_RUN) {
    const output = await rgOutput(text, files.slice(start, start + FILES_PER_RG_RUN));
    for (const file of output.split("\0").filter(Boolean)) holding.add(file);
  }
  return holding;
}

/** The NUL-ended names of the files `rg` found `text` in. */
async function rgOutput(text: string, files: string[]): Promise<string> {
  const options = ["--no-config", "--files-with-matches", "--null", "--text", "--ignore-case", "--fixed-strings"];
  try {
    // The output only names files of the arguments, so it needs no limit of its own.
    const limits = { encoding: "utf8" as const, env: process.env, maxBuffer: Infinity };
    const { stdout } = await execFileAsync("rg", [...options, "--", text, ...files], limits);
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
