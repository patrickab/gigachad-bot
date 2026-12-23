// Decision asks and "Decided for you" routes (`/api/decisions`, contract decision-asks-api): one function per route.
// - Paths, parameters, bodies and answers are typed by the backend's schema through `apiClient`
import { apiClient, dataOf } from "../http/request"
import type {
  Ask, AskAnswerChoice, DecidedEntry, OverruleRequest,
} from "@/lib/domain/decisions"

/** The open asks, oldest first. */
export async function listOpenAsks(): Promise<Ask[]> {
  const { asks } = await dataOf(apiClient.GET("/api/decisions/asks"))
  return asks
}

/** Stores the answer, then delivers it; the returned ask's `delivery` says whether it reached the asker. 409 once answered. */
export async function answerAsk(askId: string, choice: AskAnswerChoice): Promise<Ask> {
  const path = { ask_id: askId }
  return dataOf(apiClient.POST("/api/decisions/asks/{ask_id}/answer", { params: { path }, body: choice }))
}

/** Recorded entries, plus the factory's decisions of the Pi session `origin` when given; newest first. */
export async function listDecided(origin: string | null = null): Promise<DecidedEntry[]> {
  // openapi-fetch leaves a null query parameter out
  const { entries } = await dataOf(apiClient.GET("/api/decisions/decided", { params: { query: { origin } } }))
  return entries
}

/** Stores the overrule, then delivers it to the decider. 409 once overruled. */
export async function overruleDecided(overrule: OverruleRequest): Promise<DecidedEntry> {
  return dataOf(apiClient.POST("/api/decisions/decided/overrule", { body: overrule }))
}
