// Calls to the chat routes: the answer stream, saved chats with their branches, and search.
import type { SSEStreamResult } from "../http/sse"
import type { components } from "../generated/openapi"
import { encodePath } from "../urls"
import { apiClient, dataOf, request, sseStream } from "../http/request"
import type { BranchMeta, ChatHistoriesResponse, ChatHistory } from "@/lib/domain/histories"
import type { ChatRequest, Message, PlotFigure, Usage } from "@/lib/domain/types"

type Schemas = components["schemas"]

/** Stream the model's answer. Tool options are sent only when a tool is offered. */
export function createChatStream({ tools, tool_options, reasoning_effort, ...fields }: ChatRequest): SSEStreamResult {
  const body: Record<string, unknown> = { ...fields }

  if (tools?.length) {
    body.tools = tools
    body.tool_options = tool_options ?? {}
  }
  if (reasoning_effort) body.reasoning_effort = reasoning_effort

  return sseStream("/chat", body)
}

/** The skills a plain chat calls by opening a message with `$<name>`. */
export function fetchChatSkills(): Promise<Schemas["ChatSkillEntry"][]> {
  return dataOf(apiClient.GET("/api/chat/skills"))
}

/** The figure of a plot stored as the sandbox file `assetPath`, which never changes. */
export async function fetchPlotFigure(assetPath: string): Promise<PlotFigure> {
  return request<PlotFigure>(`/assets/${encodePath(assetPath)}`)
}

/** Fills `{filename}` keeping its folder slashes, which openapi-fetch's default serializer would encode. */
function historyFilePath(pathname: string, { filename }: Record<string, unknown>): string {
  return pathname.replace("{filename}", encodePath(String(filename)))
}

export async function listChatHistories(signal?: AbortSignal): Promise<ChatHistoriesResponse> {
  return dataOf(apiClient.GET("/api/chat-histories", { signal }))
}

export async function fetchBranchMeta(signal?: AbortSignal): Promise<Record<string, BranchMeta>> {
  return dataOf(apiClient.GET("/api/chat-histories/branch-meta", { signal }))
}

export async function loadChatHistory(filename: string): Promise<ChatHistory> {
  const history = await dataOf(apiClient.GET("/api/chat-histories/{filename}", { params: { path: { filename } }, pathSerializer: historyFilePath }))
  // The schema leaves saved messages and usage untyped
  return history as ChatHistory
}

/** Omitting a field leaves it unchanged server-side. */
export interface SaveChatOptions {
  chatId?: string
  title?: string
  usage?: Usage
  /** Refuse the save (412) unless the stored chat still has this revision. */
  expectedRevision?: string
}

/** The request body that saves a chat, loose or as a project's tab. */
export function savedChatBody(messages: Message[], options: SaveChatOptions) {
  return {
    messages, chat_id: options.chatId ?? null, title: options.title ?? null, usage: options.usage ?? null,
    expected_revision: options.expectedRevision ?? null,
  }
}

export async function saveChatHistory(filename: string, messages: Message[], options: SaveChatOptions): Promise<Schemas["SavedChat"]> {
  const body = savedChatBody(messages, options)
  return dataOf(apiClient.PUT("/api/chat-histories/{filename}", { params: { path: { filename } }, pathSerializer: historyFilePath, body }))
}

export async function moveHistoryItem(filename: string, targetDir: string): Promise<Schemas["MovedChat"]> {
  return dataOf(apiClient.POST("/api/chat-histories/move", { body: { filename, target_dir: targetDir } }))
}

export async function createBranch(parentFile: string, branchMessageIdx: number): Promise<{ status: string; child_file: string; chat_id: string }> {
  return dataOf(apiClient.POST("/api/chat-histories/branch", { body: { parent_file: parentFile, branch_message_idx: branchMessageIdx } }))
}

export async function mergeBranch(childFile: string): Promise<{ status: string }> {
  return dataOf(apiClient.POST("/api/chat-histories/merge", { body: { child_file: childFile } }))
}

export async function cascadeDelete(filename: string): Promise<{ status: string; deleted: string[] }> {
  const path = { filename }
  return dataOf(apiClient.DELETE("/api/chat-histories/cascade/{filename}", { params: { path }, pathSerializer: historyFilePath, keepalive: true }))
}

/** A chat of the user, project chats included. */
export type ChatListing = Schemas["ChatListing"]

/** One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text. */
export type ChatSearchMatch = Schemas["ChatSearchMatch"]

/** A chat holding the query, with its first matches. */
export type ChatSearchHit = Schemas["ChatSearchHit"]

/** Every chat of the user, newest first. */
export async function listAllChats(signal?: AbortSignal): Promise<ChatListing[]> {
  const { chats } = await dataOf(apiClient.GET("/api/chat-histories/all", { signal }))
  return chats
}

/** Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats. */
export async function searchChats(query: string, limit = 20, signal?: AbortSignal): Promise<ChatSearchHit[]> {
  const { hits } = await dataOf(apiClient.GET("/api/chat-histories/search", { params: { query: { q: query, limit } }, signal }))
  return hits
}

/** The names of the tools a chat may enable. */
export async function fetchChatTools(signal?: AbortSignal): Promise<string[]> {
  return dataOf(apiClient.GET("/api/chat/tools", { signal }))
}
