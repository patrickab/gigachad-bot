// The findings of a repository's explorations through the backend relay `/api/pi/findings*`, read only.
import { apiClient, dataOf } from "../http/request"

/** The paths of the explorations kept for the repository at folder `repo`, the last changed first. */
export async function listExplorations(repo: string): Promise<string[]> {
  const { explorations } = await dataOf(apiClient.GET("/api/pi/findings", { params: { query: { repo } } }))
  return explorations
}

/** The findings of the exploration at `path` as Markdown. */
export async function loadFindingsOverview(path: string): Promise<string> {
  const { markdown } = await dataOf(apiClient.GET("/api/pi/findings/overview", { params: { query: { path } } }))
  return markdown
}
