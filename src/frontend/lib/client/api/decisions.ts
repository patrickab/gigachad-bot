// Calls to the decision routes: the decisions the factory's supervisors made for the user.
import { apiClient, dataOf } from "../http/request"
import type { DecidedEntry, OverruleRequest } from "@/lib/domain/decisions"

/** The factory's decisions of the session `origin`, newest first. */
export async function listDecided(origin: string): Promise<DecidedEntry[]> {
  const { entries } = await dataOf(apiClient.GET("/api/decisions/decided", { params: { query: { origin } } }))
  return entries
}

/** Overrule a decision and tell its decider. Rejects with ApiError 409 once overruled. */
export async function overruleDecided(overrule: OverruleRequest): Promise<DecidedEntry> {
  return dataOf(apiClient.POST("/api/decisions/decided/overrule", { body: overrule }))
}
