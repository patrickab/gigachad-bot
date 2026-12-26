// Pi agent routes: repositories, agents, `@` completion, pasted videos, Pi packages and genai-host settings (`backend/routes/pi.py`).
// - Typed by the backend's schema through `apiClient`; the paste's multipart form comes from a body serializer over a placeholder body
import type { AgentChoice } from "@/lib/domain/threads"
import type { components } from "../generated/openapi"
import { apiClient, dataOf, fileForm } from "../http/request"

type Schemas = components["schemas"]

export type PiRepository = Schemas["RepositoryOut"]

/** Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd). */
export type PiFileScope = { repo: string } | { cwd: string }

const PI_FILE_LIMIT = 500

/** Git checkouts directly under `~/git` a Pi session may start in. */
export async function fetchPiRepositories(): Promise<PiRepository[]> {
  return dataOf(apiClient.GET("/api/pi/repos"))
}

/** The agents a new thread can start with on the asked host, the owner's own first. */
export function fetchAgents(signal?: AbortSignal): Promise<AgentChoice[]> {
  return dataOf(apiClient.GET("/api/pi/agents", { signal }))
}

/** Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion. */
export async function fetchPiFiles(scope: PiFileScope): Promise<string[]> {
  const query = { ...scope, limit: PI_FILE_LIMIT }
  const { files } = await dataOf(apiClient.GET("/api/pi/files", { params: { query } }))
  return files.map((file) => file.path)
}

/** Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`). */
export async function pastePiVideo(video: File, scope: PiFileScope): Promise<string> {
  // The schema types the multipart body as its fields: the serializer sends the form instead, which openapi-fetch sends with its boundary
  const bodySerializer = () => fileForm(video)
  const { mention } = await dataOf(apiClient.POST("/api/pi/pastes", { params: { query: scope }, body: { file: "" }, bodySerializer }))
  return mention
}

/** A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source. */
export type PiInstalledPackage = Schemas["InstalledPackage"]

export async function fetchPiPackages(signal?: AbortSignal): Promise<PiInstalledPackage[]> {
  return dataOf(apiClient.GET("/api/pi/packages", { signal }))
}
