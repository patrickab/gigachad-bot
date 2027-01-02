// The backend values every tab shows, such as models, projects, documents, file mounts and chat histories, one shared
// resource each, and the functions that read them again after a change.

import { createResource, loadWithRetries, refresh, resourceFamily, revalidateStale, type Resource } from "./resource"
import {
  fetchAgents, fetchBackendConfig, fetchBranchMeta, fetchChatTools, fetchClaudeAccounts, fetchClaudeApiKeys, fetchHosts, fetchModels, fetchPiCatalog, fetchPreviewModels, fetchPrompts, fetchProviderUsage, fetchReasoningLevels, fetchWorktrees, fileRootTree, fileRootsEnabled, listAllDocuments,
  listChatHistories, listNotes, listPlugins, listProjectDocuments, listProjects, loadTemplateSets, readArchitecture,
  type ApiCredit, type ClaudeAccounts, type ShownFolders,
} from "../api"
import { getDeviceId } from "../http/deviceId"
import { ApiError } from "../http/request"
import { onFileChange, onFileMove, onFileRemoval } from "./fileEvents"
import { subscribeToChanges, syncCursorReady } from "../streams/changes"
import { architectureSlug, isArchitecturePath } from "@/lib/domain/architecturePaths"
import { isNewFileIn } from "@/lib/domain/files"
import type { ProjectDocument } from "@/lib/domain/projects"
import type { ProviderUsageReport } from "@/lib/domain/types"
import { isInside } from "@/lib/paths"

// Each read calls the client only when it loads: tests that mock part of the client must still be able to import this module

/** For values read again without a known change: an answer equal as JSON keeps the held value, so nothing renders. */
export const KEEP_EQUAL = { same: (current: unknown, next: unknown) => JSON.stringify(current) === JSON.stringify(next) }

/** The backend's config for this login: default models, host access, Neovim, the animated background. */
export const backendConfigResource = createResource((signal) => fetchBackendConfig(signal))

/** What a preview's model calls run on, null outside a preview. */
export const previewModelsResource = createResource((signal) => fetchPreviewModels(signal))

const isRefusedLogin = (cause: unknown) => cause instanceof ApiError && (cause.status === 401 || cause.status === 403)

/**
 * Load the config for a page without a `SettingsProvider`, again until it is read; a refused login (401, 403) is not
 * repeated. Returns the stop.
 */
export function loadBackendConfigAtStart(): () => void {
  const stopped = new AbortController()
  // Another reader may have loaded it since the last attempt
  const loadUnlessHeld = async (signal: AbortSignal) => backendConfigResource.get() ?? backendConfigResource.load(signal)
  void loadWithRetries(loadUnlessHeld, stopped.signal, (cause) => !isRefusedLogin(cause)).catch(() => {})
  return () => stopped.abort()
}

/** The names of the tools a chat may enable. */
export const chatToolsResource = createResource((signal) => fetchChatTools(signal))

export const modelsResource = createResource((signal) => fetchModels(signal))

/** Models the Pi gateway serves, with each one's context window and thinking ladder. */
export const piCatalogResource = createResource(() => fetchPiCatalog())

/** The agents a new thread can start with, whose files the owner edits outside the app. */
export const agentsResource = createResource((signal) => fetchAgents(signal), KEEP_EQUAL)

/** Resolved system prompt per prompt slug. */
export const promptsResource = createResource((signal) => fetchPrompts(signal))

/** Reasoning levels a model accepts, `[]` when it cannot reason. */
export const reasoningLevelsResource = resourceFamily(async (model, signal) => (await fetchReasoningLevels(model, signal)).levels)

/** The plugins of every project that has one, by project slug; their folders change without an event. */
export const pluginsResource = createResource((signal) => listPlugins(signal), KEEP_EQUAL)

/** Whether any file root is mounted. */
export const fileRootsEnabledResource = createResource(async (signal) => (await fileRootsEnabled(signal)).enabled)

/** Subscription usage of the logins that have limits, null before the first read answered, and whether the latest read failed. */
export interface ProviderUsageState {
  reports: ProviderUsageReport[] | null
  failed: boolean
}

/** Read the usage, `skipCache` past the server's 5 minute cache. A failure keeps the reports read before. */
async function readProviderUsage(skipCache: boolean): Promise<ProviderUsageState> {
  try {
    return { reports: (await fetchProviderUsage(skipCache)).reports.filter((report) => !report.no_limits), failed: false }
  } catch {
    return { reports: providerUsageResource.get()?.reports ?? null, failed: true }
  }
}

export const providerUsageResource: Resource<ProviderUsageState> = createResource(() => readProviderUsage(false))

/** The Claude subscriptions Pi can use; a switch on another host shows with the next read. */
export const claudeAccountsResource: Resource<ClaudeAccounts> = createResource((signal) => fetchClaudeAccounts(signal))

/** The API credits of the Claude accounts, spent once all subscriptions are used up. Host-access logins only. */
export const claudeApiKeysResource: Resource<ApiCredit[]> = createResource((signal) => fetchClaudeApiKeys(signal))

/** Read usage past the server's cache into `providerUsageResource`. */
export async function refreshProviderUsage(): Promise<void> {
  providerUsageResource.set(await readProviderUsage(true))
}

/** The hosts of the network; each read asks them again whether they answer. */
export const hostsResource = createResource((signal) => fetchHosts(signal))

export const projectsResource = createResource((signal) => listProjects(signal), KEEP_EQUAL)

/** Canvases and notes outside any project. */
export const notesResource = createResource((signal) => listNotes(signal))

/** The files each project lists, by project slug, none for a project that no longer exists. */
export const projectDocumentsResource = resourceFamily(async (slug, signal) => {
  try {
    return await listProjectDocuments(slug, signal)
  } catch (cause) {
    // A deleted or renamed project answers not found, its list holds nothing any more.
    if (cause instanceof ApiError && cause.status === 404) return []
    throw cause
  }
}, KEEP_EQUAL)

/** Every document any project references, the document picker's global list. */
export const allDocumentsResource = createResource(() => listAllDocuments())

/** The key of `rootTreeResource`; the same folders in another order are the same key. */
export const rootTreeKey = ({ worktrees = [], expanded = [], whole = [] }: ShownFolders = {}): string =>
  JSON.stringify({ worktrees, expanded: expanded.toSorted(), whole } satisfies ShownFolders)

/** The file mounts' tree by `rootTreeKey`. A folder without `children` is not listed yet: its key names it once it is shown. */
export const rootTreeResource = resourceFamily(async (key, signal) => (await fileRootTree(JSON.parse(key) as ShownFolders, signal)).tree, KEEP_EQUAL)

/** The key of `worktreesResource`: a mount and the checkout selected for it, whose status is read too. */
export const worktreesKey = (mount: string, checkout?: string): string => checkout ? `${mount}\n${checkout}` : mount

/** Worktrees of each mount, by `worktreesKey`. */
export const worktreesResource = resourceFamily((key) => {
  const [mount, checkout] = key.split("\n")
  return fetchWorktrees(mount, checkout)
}, KEEP_EQUAL)

/** The LaTeX template sets a new file can start from. */
export const templateSetsResource = createResource(() => loadTemplateSets())

/** A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives. */
export const architectureResource = resourceFamily(async (slug) => {
  await syncCursorReady()
  return readArchitecture(slug)
}, KEEP_EQUAL)

/** Every chat history file and the branch metadata of each, read together. */
export const historiesResource = createResource(async (signal) => {
  const [histories, branchMeta] = await Promise.all([listChatHistories(signal), fetchBranchMeta(signal)])
  return { files: [...(histories.files ?? [])].sort((a, b) => a.localeCompare(b)), branchMeta }
})

/** Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it. */
export async function refreshProjectDocuments(scope: string): Promise<void> {
  await Promise.all([scope ? projectDocumentsResource(scope) : notesResource, allDocumentsResource].map(refresh))
}

/** Every document list: the loose notes, each project's documents and all documents. */
const documentLists = () => [notesResource, ...projectDocumentsResource.members(), allDocumentsResource]

/** Read every document list again, after a change that can reach any project's list. */
export async function refreshDocumentLists(): Promise<void> {
  await Promise.all(documentLists().map(refresh))
}

/** Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away. */
export function forgetProjectDocuments(slug: string): void {
  projectDocumentsResource(slug).set([])
  allDocumentsResource.invalidate()
}

/** Read the file mount tree again, after this device mounted, unmounted or changed files on disk. */
export async function refreshRootTree(): Promise<void> {
  await Promise.all(rootTreeResource.members().map(refresh))
}

/**
 * Read again what can change without a change event, for a tab that comes to the front: project lists and architectures
 * that show files on disk, plugins, and every value whose latest re-read failed.
 */
export function revalidateOnActivation(): void {
  // A folder entry embeds its disk tree, and a file mount keeps architecture sources on disk
  const diskBacked = projectDocumentsResource.members().filter((list) => list.get()?.some((doc) => doc.children || isArchitecturePath(doc.path)))
  for (const resource of [...diskBacked, ...architectureResource.members()]) resource.invalidate()
  pluginsResource.invalidate()
  revalidateStale()
}

/** Read every loaded mount tree again and the worktrees of `mount` alone, whose shown `checkout` changed: each list costs a git status. */
export function revalidateCheckout(mount: string, checkout: string): void {
  for (const resource of rootTreeResource.members()) resource.invalidate()
  worktreesResource(worktreesKey(mount, checkout === mount ? undefined : checkout)).invalidate()
}

/** Read every loaded mount tree and every mount's loaded worktrees again. */
export function revalidateMounts(): void {
  for (const resource of [...rootTreeResource.members(), ...worktreesResource.members()]) resource.invalidate()
}

/** Key of a project's directory or of its catalog entry, which lists its files; the groups are its slug and the catalog file. */
const PROJECT_KEY = /^chat\/([^/]+)(\/project\.json)?$/

/** Prefix of the loose notes' keys. */
const NOTE_PREFIX = "note/"

/** Path of the chat stored under `key`, none for the project catalog, a project's file list or any other file. */
function chatPath(key: string): string | undefined {
  const [, path, name] = /^chat\/((?:.*\/)?([^/]+\.json))$/.exec(key) ?? []
  return name === "project.json" || name === "projects-meta.json" ? undefined : path
}

/** Call `listener` with the history file of every chat another device wrote, moved away or deleted. Returns the unsubscribe. */
export function onChatChange(listener: (historyFile: string) => void): () => void {
  return subscribeToChanges((event) => {
    const historyFile = event.resource_kind === "document" ? chatPath(event.resource_key) : undefined
    if (historyFile) listener(historyFile)
  })
}

/** Whether the chat histories hold the chat at `path`: `files` has those outside projects, `branchMeta` also the projects'. */
function isListedChat(path: string): boolean {
  const histories = historiesResource.get()
  return histories !== undefined && (histories.files.includes(path) || path in histories.branchMeta)
}

/** `documents` without the entries at or inside the deleted `path`, the same array when none is. */
function withoutRemoved(documents: ProjectDocument[], path: string): ProjectDocument[] {
  const kept = documents.filter((doc) => !isInside(doc.path, path))
  return kept.length === documents.length ? documents : kept
}

/** Keep the projects, the document lists, the file mounts, the chat histories, the models and the prompts current with changes made on any device, this one included. Returns the stop. */
export function watchDocumentLists(): () => void {
  let seenHistories = historiesResource.get()
  const stops = [
    subscribeToChanges((event) => {
      if (event.resource_kind === "vault_root") {
        // Also after a listing of Pi sessions, which mounts their repositories. A project's folder can be a mount
        revalidateMounts()
        fileRootsEnabledResource.invalidate()
        projectsResource.invalidate()
      }
      if (event.resource_kind !== "document") return
      const key = event.resource_key
      if (key.startsWith("model/")) {
        modelsResource.invalidate()
        // The config carries the default models
        backendConfigResource.invalidate()
      }
      if (key.startsWith("prompt/")) promptsResource.invalidate()
      // Creates, renames and deletes of projects all rewrite the catalog.
      if (key === "chat/projects-meta.json") projectsResource.invalidate()
      const chat = chatPath(key)
      // Every answer autosaves its chat, which changes nothing the histories list.
      if (chat && !(event.operation === "write" && isListedChat(chat))) historiesResource.invalidate()
      // This device's own writes set their answer
      if (key.startsWith("graph/") && event.device_id !== getDeviceId()) architectureResource(key.split("/")[1]).invalidate()
      const [, project, catalog] = PROJECT_KEY.exec(key) ?? []
      if (project && event.operation === "delete") {
        forgetProjectDocuments(project)
      } else if (project && catalog) {
        projectDocumentsResource(project).invalidate()
        allDocumentsResource.invalidate()
      } else if (key.startsWith(NOTE_PREFIX)) {
        const listed = notesResource.get()?.some((note) => note.path === key)
        if (event.operation === "move" || (event.operation === "write" && !listed)) notesResource.invalidate()
      } else if (isArchitecturePath(key)) {
        // The catalog entry never names architecture sources, the project's list holds them all the same.
        const list = projectDocumentsResource(architectureSlug(key))
        const documents = list.get()
        if (!documents) return
        if (event.operation === "delete") {
          const kept = withoutRemoved(documents, key)
          if (kept !== documents) list.set(kept)
        } else if (!documents.some((doc) => doc.path === key)) {
          list.invalidate()
        }
      }
    }, { ownDevice: true }),
    onFileRemoval((path) => {
      for (const list of documentLists()) {
        const documents = list.get()
        if (!documents) continue
        const kept = withoutRemoved(documents, path)
        if (kept !== documents) list.set(kept)
        if (kept.some((doc) => doc.children && path !== doc.path && isInside(path, doc.path))) list.invalidate()
      }
    }),
    onFileChange(() => true, (path) => {
      for (const list of [...projectDocumentsResource.members(), ...rootTreeResource.members()]) {
        if (isNewFileIn(list.get() ?? [], path)) list.invalidate()
      }
    }),
    onFileMove(({ from }) => {
      if (from.startsWith("/")) for (const tree of rootTreeResource.members()) tree.invalidate()
    }),
    historiesResource.subscribe(() => {
      // The projects' entries show the chats' labels, which their own startup read already took from the first histories
      const first = seenHistories === undefined
      seenHistories = historiesResource.get()
      if (!first) projectsResource.invalidate()
    }),
  ]
  return () => stops.forEach((stop) => stop())
}
