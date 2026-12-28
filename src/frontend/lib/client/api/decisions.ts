// Calls to the decision routes: the questions agents ask the user, and the decisions they made themselves.
import { apiClient, dataOf } from "../http/request"
import type {
  Ask, AskAnswerChoice, DecidedEntry, OverruleRequest,
} from "@/lib/domain/decisions"

/** The open asks, oldest first. */
export async function listOpenAsks(): Promise<Ask[]> {
  const { asks } = await dataOf(apiClient.GET("/api/decisions/asks"))
  return asks
}

/** Answer an ask; the returned one's `delivery` says whether that reached the asker. Rejects with ApiError 409 once answered. */
export async function answerAsk(askId: string, choice: AskAnswerChoice): Promise<Ask> {
  const path = { ask_id: askId }
  return dataOf(apiClient.POST("/api/decisions/asks/{ask_id}/answer", { params: { path }, body: choice }))
}

/** Recorded entries, plus the factory's decisions of the Pi session `origin` when given; newest first. */
export async function listDecided(origin: string | null = null): Promise<DecidedEntry[]> {
  const { entries } = await dataOf(apiClient.GET("/api/decisions/decided", { params: { query: { origin } } }))
  return entries
}

/** Overrule a decision and tell its decider. Rejects with ApiError 409 once overruled. */
export async function overruleDecided(overrule: OverruleRequest): Promise<DecidedEntry> {
  return dataOf(apiClient.POST("/api/decisions/decided/overrule", { body: overrule }))
}
