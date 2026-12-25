// The findings of a repository's explorations through the backend relay `/api/pi/findings*`, read only.
import { apiClient, dataOf } from "../http/request"

/** The paths of the explorations kept for the repository at folder `repo`, the last changed first; with `sessions` only those holding a finding these agent sessions recorded. */
export async function listExplorations(repo: string, sessions: readonly string[] = []): Promise<string[]> {
  const { explorations } = await dataOf(apiClient.GET("/api/pi/findings", { params: { query: { repo, session: [...sessions] } } }))
  return explorations
}

/** The findings of the exploration at `path` as Markdown, with `sessions` only those these recorded. */
export async function loadFindingsOverview(path: string, sessions: readonly string[] = []): Promise<string> {
  const { markdown } = await dataOf(apiClient.GET("/api/pi/findings/overview", { params: { query: { path, session: [...sessions] } } }))
  return markdown
}
