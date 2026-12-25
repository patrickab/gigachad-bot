// Project, kanban card and project tab routes under /api/projects, typed by the backend's schema through `apiClient`.
// - A kanban card's `state` is a plain string on the wire: answers are narrowed to the UI's `KanbanCard` and `ProjectData` by assertion
import { saveChatHistory } from "./chat"
import { apiClient, dataOf } from "../http/request"
import type { components } from "../generated/openapi"
import { parseHistoryFile } from "@/lib/domain/historyFile"
import type { KanbanCard, ProjectData, ProjectListItem } from "@/lib/domain/projects"
import type { Message, Usage } from "@/lib/domain/types"

type SaveTabRequest = components["schemas"]["SaveTabRequest"]
type SavedTab = components["schemas"]["SavedTab"]

export async function listProjects(signal?: AbortSignal): Promise<ProjectListItem[]> {
  const { projects } = await dataOf(apiClient.GET("/api/projects", { signal }))
  return projects
}

const projectPath = (slug: string) => ({ path: { slug } })
const cardPath = (slug: string, cardId: string) => ({ path: { slug, card_id: cardId } })

export async function loadProject(name: string): Promise<ProjectData> {
  return dataOf(apiClient.GET("/api/projects/{slug}", { params: projectPath(name) })) as Promise<ProjectData>
}

export async function createProject(name: string): Promise<ProjectData> {
  return dataOf(apiClient.POST("/api/projects", { body: { name } })) as Promise<ProjectData>
}

export async function deleteProject(name: string): Promise<void> {
  // keepalive: a deletion committed while the page unloads still reaches the backend
  await dataOf(apiClient.DELETE("/api/projects/{slug}", { params: projectPath(name), keepalive: true }))
}

export async function setProjectArchived(slug: string, archived: boolean): Promise<void> {
  await dataOf(apiClient.PATCH("/api/projects/{slug}", { params: projectPath(slug), body: { archived } }))
}

export function renameProject(slug: string, name: string): Promise<{ name: string; slug: string; archived: boolean }> {
  return dataOf(apiClient.PATCH("/api/projects/{slug}", { params: projectPath(slug), body: { name } }))
}

export async function addProjectCard(name: string, title: string, description: string = "", state: string = "backlog"): Promise<KanbanCard> {
  const body = { title, description, state }
  return dataOf(apiClient.POST("/api/projects/{slug}/cards", { params: projectPath(name), body })) as Promise<KanbanCard>
}

export async function moveProjectCard(name: string, cardId: string, state: string): Promise<KanbanCard> {
  const params = cardPath(name, cardId)
  return dataOf(apiClient.PATCH("/api/projects/{slug}/cards/{card_id}", { params, body: { state } })) as Promise<KanbanCard>
}

export async function deleteProjectCard(name: string, cardId: string): Promise<void> {
  const params = cardPath(name, cardId)
  await dataOf(apiClient.DELETE("/api/projects/{slug}/cards/{card_id}", { params, keepalive: true }))
}

/** Omitting a field leaves it unchanged server-side. */
interface SaveProjectTabOptions {
  chatId?: string
  title?: string
  usage?: Usage
  /** Refuse the save (412) unless the stored chat still has this revision. */
  expectedRevision?: string
}

export async function saveProjectTab(name: string, filename: string, messages: Message[], opts: SaveProjectTabOptions = {}): Promise<SavedTab> {
  // The schema types messages as open records, which the `Message` interface does not declare itself to be
  const wireMessages = messages as unknown as SaveTabRequest["messages"]
  const usage = opts.usage ? { ...opts.usage } : null
  const body: SaveTabRequest = {
    messages: wireMessages, chat_id: opts.chatId ?? null, title: opts.title ?? null, usage,
    expected_revision: opts.expectedRevision ?? null,
  }
  const params = { path: { slug: name, filename } }
  return dataOf(apiClient.PUT("/api/projects/{slug}/tabs/{filename}", { params, body }))
}

/**
 * Save a chat to `historyFile`: through its project's tab when it belongs to `projectSlug`, as a plain history otherwise.
 * Resolves to the chat's new revision. With an `expectedRevision` the file no longer has, rejects with an `ApiError` of status 412.
 */
export async function saveChat(
  historyFile: string, projectSlug: string | null, messages: Message[],
  opts: { chatId: string; title: string; usage?: Usage; expectedRevision?: string },
): Promise<string> {
  const { slug, filename } = parseHistoryFile(historyFile)
  const isOfProject = slug !== null && slug === projectSlug
  const saved = isOfProject ? await saveProjectTab(slug, filename, messages, opts) : await saveChatHistory(historyFile, messages, opts)
  return saved.revision
}
