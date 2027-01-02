// The rows of the phone's sessions list: agent sessions and chats as one list, newest first, what a search finds of them, and
// the projects they belong to.
import { piSessionPlace, piSessionRepository } from "@/features/threads/sessionCheckouts"
import { isSessionNamed } from "@/features/threads/threadSessions"
import { backendConfigResource, searchChats, searchSessionThreads, type ChatListing, type PiRepository, type SessionRow } from "@/lib/client"
import type { ProjectListItem } from "@/lib/domain/projects"
import { abbreviatePath, baseName, dirName, shortPath, trimSlash } from "@/lib/paths"
import type { Choice } from "../ui"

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

export function sessionEntries(rows: readonly SessionRow[], chats: readonly ChatListing[], repositories: readonly PiRepository[]): SessionEntry[] {
  return [...rows.map((row) => agentEntry(row, repositories)), ...chats.map(chatEntry)].sort(byNewest)
}

/** The agent sessions `query` names by title or folder or `matches` holds, with the matched chats, newest first. */
export function matchedEntries(rows: readonly SessionRow[], query: string, matches: readonly SessionMatch[], repositories: readonly PiRepository[]): SessionEntry[] {
  const matchedThreadIds = new Set(matches.flatMap((match) => (match.kind === "thread" ? [match.threadId] : [])))
  const matchedRows = rows.filter((row) => isSessionNamed(row, query) || matchedThreadIds.has(row.thread.threadId))
  const matchedChats = matches.flatMap((match) => (match.kind === "chat" ? [match.chat] : []))
  return sessionEntries(matchedRows, matchedChats, repositories)
}

/**
 * The project of an entry: the checkout of its folder, else that folder. A chat's folder is its project's; a project without
 * one is a group of its own, and a chat outside every project has none.
 */
export function entryProject(entry: SessionEntry, repositories: readonly PiRepository[], projects: readonly ProjectListItem[]): Choice | null {
  const folderChoice = (cwd: string): Choice => {
    const path = trimSlash(piSessionRepository({ cwd }, repositories)?.path ?? cwd)
    return { value: path, label: baseName(path) || path, detail: abbreviatePath(shortPath(path)) }
  }
  if (entry.kind === "agent") return folderChoice(entry.row.cwd)
  const slug = entry.chat.projectSlug
  if (!slug) return null
  const folder = projects.find((project) => project.slug === slug)?.folder
  return folder ? folderChoice(folder) : { value: `project:${slug}`, label: slug }
}

/** Threads and chats whose content holds `query`; chats alone for a login without host access. */
export async function searchSessions(query: string, signal: AbortSignal): Promise<SessionMatch[]> {
  // The backend refuses such a login the thread search, which would fail the chat search with it
  const areThreadsRefused = backendConfigResource.get()?.host_access === false
  const threadSearch = areThreadsRefused ? [] : searchSessionThreads(query, signal)
  const [threadResults, chatHits] = await Promise.all([threadSearch, searchChats(query, CHAT_SEARCH_LIMIT, signal)])
  return [
    ...threadResults.map((result): SessionMatch => ({ kind: "thread", threadId: result.threadId })),
    ...chatHits.map(({ historyFile, projectSlug, title, updatedAt }): SessionMatch => ({ kind: "chat", chat: { historyFile, projectSlug, title, updatedAt } })),
  ]
}
