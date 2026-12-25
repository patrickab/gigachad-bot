// The rows of the phone's sessions list: agent sessions (`SessionRow`) and chat sessions (`ChatListing`) as one list,
// newest first, the subset a search found, and the projects they belong to.
// - A search finds agent sessions by content (the engine's thread search) and by title and folder, chats by the server's
//   chat search
// - An agent session's place and project follow `features/threads/sessionCheckouts`, so desktop and phone name it alike
// - A chat a search found shows even when the chat listing has not caught up with it
import { piSessionPlace, piSessionRepository } from "@/features/threads/sessionCheckouts"
import { isSessionNamed } from "@/features/threads/threadSessions"
import { searchChats, searchSessionThreads, type ChatListing, type PiRepository, type SessionRow } from "@/lib/client"
import { abbreviatePath, baseName, dirName, shortPath, trimSlash } from "@/lib/paths"
import type { Choice } from "../ui"

/** Most chats one search asks for: the backend's ceiling, so the list filters as wide as it can. */
const CHAT_SEARCH_LIMIT = 100
const UNTITLED_CHAT = "Untitled chat"

interface EntryFields {
  key: string
  title: string
  /** The folder or project the session belongs to, "" when it names none. */
  place: string
  updatedAt: string
}

export type SessionEntry =
  | (EntryFields & { kind: "agent"; row: SessionRow })
  | (EntryFields & { kind: "chat"; chat: ChatListing })

/** What a search found: a thread by its id, a chat with its listing. */
export type SessionMatch = { kind: "thread"; threadId: string } | { kind: "chat"; chat: ChatListing }

function agentEntry(row: SessionRow, repositories: readonly PiRepository[]): SessionEntry {
  // Abbreviates the folder of a session outside every checkout, a checkout's name stays whole
  const place = abbreviatePath(piSessionPlace(row, repositories))
  return { kind: "agent", key: row.key, title: row.title, place, updatedAt: row.updatedAt, row }
}

function chatEntry(chat: ChatListing): SessionEntry {
  const place = chat.projectSlug ?? dirName(chat.historyFile)
  return { kind: "chat", key: `chat:${chat.historyFile}`, title: chat.title.trim() || UNTITLED_CHAT, place, updatedAt: chat.updatedAt, chat }
}

const byNewest = (left: SessionEntry, right: SessionEntry) => Date.parse(right.updatedAt) - Date.parse(left.updatedAt)

/** Agent sessions and chats as one list, newest first. */
export function sessionEntries(rows: readonly SessionRow[], chats: readonly ChatListing[], repositories: readonly PiRepository[]): SessionEntry[] {
  return [...rows.map((row) => agentEntry(row, repositories)), ...chats.map(chatEntry)].sort(byNewest)
}

/** The agent sessions `query` names or whose content a search found, with the chats it found, newest first. */
export function matchedEntries(rows: readonly SessionRow[], query: string, matches: readonly SessionMatch[], repositories: readonly PiRepository[]): SessionEntry[] {
  const matchedThreadIds = new Set(matches.flatMap((match) => (match.kind === "thread" ? [match.threadId] : [])))
  const matchedRows = rows.filter((row) => isSessionNamed(row, query) || matchedThreadIds.has(row.thread.threadId))
  const matchedChats = matches.flatMap((match) => (match.kind === "chat" ? [match.chat] : []))
  return sessionEntries(matchedRows, matchedChats, repositories)
}

/** A folder name and its project's slug alike, whatever separates their words. */
const bareName = (name: string) => name.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "")

/**
 * The project of an entry, null for a chat outside every project.
 *
 * - An agent session's is its checkout, worktrees under their main checkout; outside every checkout the folder it ran in
 * - A chat's is the checkout named like its project, so a project's chats and agent sessions stand together; else the project itself
 */
export function entryProject(entry: SessionEntry, repositories: readonly PiRepository[]): Choice | null {
  const folderChoice = (path: string): Choice => ({ value: path, label: baseName(path) || path, detail: abbreviatePath(shortPath(path)) })
  if (entry.kind === "agent") return folderChoice(trimSlash(piSessionRepository(entry.row, repositories)?.path ?? entry.row.cwd))
  const slug = entry.chat.projectSlug
  if (!slug) return null
  const checkout = repositories.find(({ path }) => bareName(baseName(trimSlash(path))) === bareName(slug))
  return checkout ? folderChoice(trimSlash(checkout.path)) : { value: `project:${slug}`, label: slug }
}

/** Threads and chats whose content holds `query`, asked of both server searches at once. */
export async function searchSessions(query: string, signal: AbortSignal): Promise<SessionMatch[]> {
  const [threadResults, chatHits] = await Promise.all([searchSessionThreads(query, signal), searchChats(query, CHAT_SEARCH_LIMIT, signal)])
  return [
    ...threadResults.map((result): SessionMatch => ({ kind: "thread", threadId: result.threadId })),
    ...chatHits.map(({ historyFile, projectSlug, title, updatedAt }): SessionMatch => ({ kind: "chat", chat: { historyFile, projectSlug, title, updatedAt } })),
  ]
}
