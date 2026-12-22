// Finding and organising sessions on the t3 fork: listing, search, archive and pin.
// - `list` reads the fork's shell snapshots (active over HTTP; archived threads are only in the RPC's archived
//   snapshot; an `archived` filter reads only the one it needs), then filters, orders and pages them here: the fork
//   has no pagination. Order, page, cursor and every summary field come from that one read, so a session updated
//   meanwhile cannot move inside one call; only the status is read afterwards, from the runs of the page's threads
//   (the shell has none in the form `getSession` derives it from)
// - Without `limit` a page holds 50 sessions
// - A cursor is the sort key (`updatedAt`, id) of the last session of a page; the next page starts after it
// - Threads without a workspace path (not made by this adapter) and deleted threads are no sessions and are skipped
// - A harness subagent's child thread (lineage `relationshipToParent: "subagent"`) is a session readable by id but
//   never listed: it copies its parent's workspace path, so only its lineage tells it apart. It is dropped before
//   paging, so it never shortens a page. The fork's `searchThreads` already leaves subagent threads out
// - `search` keeps to the fork's limits: a query of 2 to 200 characters (else `invalid_input`), at most 50 matches
// - `archive` and `pin` read the thread first: an unknown one rejects `not_found`, a flag already as asked is a no-op
// - Declares the capabilities it supports in `CAPABILITIES`; `engine.ts` assembles the engine's set from it
// Works with `engine.ts` (delegates here), `mapping.ts` (session summaries) and `errors.ts`.
import {
  EngineError,
  type Capability,
  type Cursor,
  type Page,
  type SearchMatch,
  type SessionId,
  type SessionSummary,
} from "harness-bridge";

import { translatingWireErrors } from "./errors";
import { projectionSummary } from "./mapping";
import type { Wire } from "./wire";
import { SUMMARY_FIELDS, type T3Thread, type T3ThreadProjection } from "./wireTypes";

export const CAPABILITIES: ReadonlySet<Capability> = new Set(["search", "archive", "pin"]);

const DEFAULT_PAGE_SIZE = 50;
const SEARCH_QUERY_MIN_LENGTH = 2;
const SEARCH_QUERY_MAX_LENGTH = 200;
const SEARCH_MAX_RESULTS = 50;
const SHELL_PATH = "/api/orchestration/shell";
const ORCHESTRATION_HTTP_HEADERS = { "x-t3-orchestration-protocol": "2" };

/** One thread of the fork's shell snapshot, as far as listing reads it: the projection's thread fields and more. */
type ShellThread = T3Thread & {
  deletedAt?: string | null;
  lineage: { relationshipToParent?: "fork" | "subagent" | null };
};
/** `GET /api/orchestration/shell` (active threads) and `orchestration.getArchivedShellSnapshot`, as far as read. */
type ShellSnapshot = { threads: ShellThread[] };
type SearchResult = { matches: { threadId: string; snippet: string }[] };

/** A thread the adapter can answer as a session. */
type SessionThread = ShellThread & { worktreePath: string };
type SortKey = { updatedAt: string; id: string };

type ListOptions = { workspace?: string; archived?: boolean; pinned?: boolean; cursor?: Cursor; limit?: number };

export async function list(wire: Wire, opts: ListOptions = {}): Promise<Page<SessionSummary>> {
  const pageSize = pageSizeOf(opts.limit);
  const after = opts.cursor === undefined ? undefined : decodeCursor(opts.cursor);
  const threads = await sessionThreads(wire, opts.archived);
  const ordered = threads.filter((thread) => matchesFilters(thread, opts)).sort(newestFirst);
  const remaining = after === undefined ? ordered : ordered.filter((thread) => newestFirst(thread, after) > 0);
  const page = remaining.slice(0, pageSize);
  const hasMore = remaining.length > pageSize;
  const items = await Promise.all(page.map((thread) => listedSessionSummary(wire, thread)));
  const lastThread = page.at(-1);
  const nextCursor = hasMore && lastThread !== undefined ? encodeCursor(lastThread) : null;
  return { items, nextCursor };
}

export async function search(
  wire: Wire,
  query: string,
  opts: { workspace?: string; limit?: number } = {},
): Promise<SearchMatch[]> {
  const trimmedQuery = query.trim();
  const isQueryLengthAccepted =
    trimmedQuery.length >= SEARCH_QUERY_MIN_LENGTH && trimmedQuery.length <= SEARCH_QUERY_MAX_LENGTH;
  if (!isQueryLengthAccepted) {
    throw new EngineError(
      "invalid_input",
      `A search query must be ${SEARCH_QUERY_MIN_LENGTH} to ${SEARCH_QUERY_MAX_LENGTH} characters, got ${trimmedQuery.length}`,
    );
  }
  const limit = Math.min(pageSizeOf(opts.limit ?? SEARCH_MAX_RESULTS), SEARCH_MAX_RESULTS);
  const workspaceThreads = opts.workspace === undefined ? undefined : await threadsIn(wire, opts.workspace);
  if (workspaceThreads?.length === 0) return [];
  // Narrowing to the workspace's projects lets the fork's result limit count only candidate threads.
  const projectScope =
    workspaceThreads === undefined ? {} : { projectIds: [...new Set(workspaceThreads.map((thread) => thread.projectId))] };
  const result = await translatingWireErrors(
    wire.call<SearchResult>("orchestration.searchThreads", { query: trimmedQuery, limit, ...projectScope }),
  );
  const workspaceThreadIds = workspaceThreads && new Set(workspaceThreads.map((thread) => thread.id));
  const isInWorkspace = (threadId: string) => workspaceThreadIds?.has(threadId) ?? true;
  return result.matches
    .filter((match) => isInWorkspace(match.threadId))
    .map((match) => ({ session: match.threadId as SessionId, snippet: match.snippet }));
}

export async function archive(wire: Wire, id: SessionId, archived: boolean): Promise<void> {
  const session = await sessionSummary(wire, id);
  if (session.archived === archived) return;
  await dispatchThreadCommand(wire, id, archived ? "thread.archive" : "thread.unarchive");
}

export async function pin(wire: Wire, id: SessionId, pinned: boolean): Promise<void> {
  const session = await sessionSummary(wire, id);
  if (session.pinned === pinned) return;
  await dispatchThreadCommand(wire, id, pinned ? "thread.pin" : "thread.unpin");
}

/** The summary `getSession` answers; rejects `not_found` for an unknown thread. */
export async function sessionSummary(wire: Wire, id: string): Promise<SessionSummary> {
  const projection = await translatingWireErrors(
    wire.call<T3ThreadProjection>("orchestration.getThreadProjection", { threadId: id, fields: SUMMARY_FIELDS }),
  );
  return projectionSummary(projection);
}

/** The summary of a listed thread: its snapshot's fields, the status from its runs as `getSession` derives it. */
async function listedSessionSummary(wire: Wire, thread: SessionThread): Promise<SessionSummary> {
  const { runs, providerThreads } = await translatingWireErrors(
    wire.call<T3ThreadProjection>("orchestration.getThreadProjection", { threadId: thread.id, fields: SUMMARY_FIELDS }),
  );
  return projectionSummary({ thread, runs, providerThreads });
}

async function dispatchThreadCommand(wire: Wire, threadId: string, type: string): Promise<void> {
  await translatingWireErrors(
    wire.call("orchestration.dispatchCommand", { type, commandId: crypto.randomUUID(), threadId }),
  );
}

/**
 * The threads that are top-level sessions, each once: active ones (the fork's shell), archived ones (its archived snapshot),
 * or both when `archived` is left out.
 */
async function sessionThreads(wire: Wire, archived?: boolean): Promise<SessionThread[]> {
  const noThreads: Promise<ShellSnapshot> = Promise.resolve({ threads: [] });
  const [activeShell, archivedShell] = await Promise.all([
    archived === true ? noThreads : activeShellSnapshot(wire),
    archived === false ? noThreads : archivedShellSnapshot(wire),
  ]);
  const allThreads = [...activeShell.threads, ...archivedShell.threads];
  const threadsById = new Map(allThreads.map((thread) => [thread.id, thread]));
  return [...threadsById.values()].filter(isSessionThread).filter((thread) => !isSubagentThread(thread));
}

async function activeShellSnapshot(wire: Wire): Promise<ShellSnapshot> {
  const response = await translatingWireErrors(wire.http(SHELL_PATH, { headers: ORCHESTRATION_HTTP_HEADERS }));
  if (!response.ok) throw new EngineError("unavailable", `Reading the fork's threads answered ${response.status}`);
  return (await response.json()) as ShellSnapshot;
}

function archivedShellSnapshot(wire: Wire): Promise<ShellSnapshot> {
  return translatingWireErrors(wire.call<ShellSnapshot>("orchestration.getArchivedShellSnapshot", {}));
}

async function threadsIn(wire: Wire, workspace: string): Promise<SessionThread[]> {
  const threads = await sessionThreads(wire);
  return threads.filter((thread) => thread.worktreePath === workspace);
}

function isSessionThread(thread: ShellThread): thread is SessionThread {
  const isDeleted = (thread.deletedAt ?? null) !== null;
  return thread.worktreePath !== null && !isDeleted;
}

function isSubagentThread(thread: ShellThread): boolean {
  return thread.lineage.relationshipToParent === "subagent";
}

function matchesFilters(thread: SessionThread, opts: ListOptions): boolean {
  const isArchived = thread.archivedAt !== null;
  const isPinned = (thread.pinnedAt ?? null) !== null;
  const matchesWorkspace = opts.workspace === undefined || thread.worktreePath === opts.workspace;
  const matchesArchived = opts.archived === undefined || isArchived === opts.archived;
  const matchesPinned = opts.pinned === undefined || isPinned === opts.pinned;
  return matchesWorkspace && matchesArchived && matchesPinned;
}

/** Orders newest `updatedAt` first, ties by id, so a cursor names one position in the order. */
function newestFirst(first: SortKey, second: SortKey): number {
  const byUpdatedAt = Date.parse(second.updatedAt) - Date.parse(first.updatedAt);
  if (byUpdatedAt !== 0) return byUpdatedAt;
  return second.id < first.id ? -1 : second.id > first.id ? 1 : 0;
}

function pageSizeOf(limit: number | undefined): number {
  if (limit === undefined) return DEFAULT_PAGE_SIZE;
  if (!Number.isInteger(limit) || limit < 1) {
    throw new EngineError("invalid_input", `A limit must be a positive integer, got ${limit}`);
  }
  return limit;
}

function encodeCursor(thread: SortKey): Cursor {
  return JSON.stringify([thread.updatedAt, thread.id]) as Cursor;
}

function decodeCursor(cursor: Cursor): SortKey {
  const parts = parseJsonOrUndefined(cursor);
  const isSortKey = Array.isArray(parts) && parts.length === 2 && parts.every((part) => typeof part === "string");
  if (!isSortKey) throw new EngineError("invalid_input", `Not a cursor of list: ${cursor}`);
  return { updatedAt: parts[0], id: parts[1] };
}

function parseJsonOrUndefined(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}
