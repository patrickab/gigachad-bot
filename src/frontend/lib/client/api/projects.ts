// Calls to the project routes: projects, their kanban cards and the chats in their tabs.
import { savedChatBody, saveChatHistory, type SaveChatOptions } from "./chat"
import { apiClient, dataOf } from "../http/request"
import type { components } from "../generated/openapi"
import { parseHistoryFile } from "@/lib/domain/historyFile"
import type { KanbanCard, ProjectData, ProjectListItem } from "@/lib/domain/projects"
import type { Message } from "@/lib/domain/types"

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

export async function saveProjectTab(name: string, filename: string, messages: Message[], options: SaveChatOptions): Promise<SavedTab> {
  const body = savedChatBody(messages, options)
  const params = { path: { slug: name, filename } }
  return dataOf(apiClient.PUT("/api/projects/{slug}/tabs/{filename}", { params, body }))
}

/**
 * Save a chat to `historyFile`, as a tab of project `projectSlug` when it belongs to that one.
 * Resolves to the chat's new revision. With an `expectedRevision` the file no longer has, rejects with an `ApiError` of status 412.
 */
export async function saveChat(
  historyFile: string, projectSlug: string | null, messages: Message[],
  options: SaveChatOptions & { chatId: string; title: string },
): Promise<string> {
  const { slug, filename } = parseHistoryFile(historyFile)
  const isOfProject = slug !== null && slug === projectSlug
  const saved = isOfProject ? await saveProjectTab(slug, filename, messages, options) : await saveChatHistory(historyFile, messages, options)
  return saved.revision
}
