// Reads what the repo map knows of a repository, by its name there, through the backend from the machine's explorer. Needs host access.
import type { MapGraph, NodePage, SearchIndex } from "@/lib/domain/repoMap"
import { ApiError, sendUntyped } from "../http/request"

interface RevisionedAnswer<T> {
  value: T
  /** Passed back, the same answer is not sent again. */
  revision: string | null
}

/** Null when the answer still has `heldRevision`. */
async function readExplorer<T>(route: string, parameters: Record<string, string>, heldRevision: string | null = null): Promise<RevisionedAnswer<T> | null> {
  const headers: Record<string, string> = heldRevision === null ? {} : { "If-None-Match": heldRevision }
  const url = `/api/repo-map/explorer/api/${route}?${new URLSearchParams(parameters)}`
  const { data, error, response } = await sendUntyped<T>(url, { headers }, "json")
  if (response.status === 304) return null
  // The explorer refuses in plain text
  if (!response.ok) throw new ApiError(typeof error === "string" && error !== "" ? error : response.statusText, response.status)
  return { value: data as T, revision: response.headers.get("etag") }
}

export const readRepoMapGraph = (repository: string, heldRevision: string | null) =>
  readExplorer<MapGraph>("graph", { repository }, heldRevision)

export async function readRepoMapPage(repository: string, nodeId: string): Promise<NodePage> {
  return (await readExplorer<NodePage>("page", { repository, node: nodeId }))!.value
}

export async function readRepoMapSearchIndex(repository: string): Promise<SearchIndex> {
  return (await readExplorer<SearchIndex>("search-index", { repository }))!.value
}
