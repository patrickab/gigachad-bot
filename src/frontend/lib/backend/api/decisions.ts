// Decision asks and "Decided for you" routes (`/api/decisions`, contract decision-asks-api): one function per route.
import { toQuery } from "../urls"
import { post, request } from "./http"
import type {
  Ask, AskAnswerChoice, DecidedEntry, NewAsk, NewDecidedEntry, OverruleRequest,
} from "@/lib/domain/decisions"

export async function createAsk(ask: NewAsk): Promise<Ask> {
  return post<Ask>("/decisions/asks", ask)
}

/** The open asks, oldest first. */
export async function listOpenAsks(): Promise<Ask[]> {
  const { asks } = await request<{ asks: Ask[] }>("/decisions/asks")
  return asks
}

export async function getAsk(askId: string): Promise<Ask> {
  return request<Ask>(`/decisions/asks/${encodeURIComponent(askId)}`)
}

/** Stores the answer, then delivers it; the returned ask's `delivery` says whether it reached the asker. 409 once answered. */
export async function answerAsk(askId: string, choice: AskAnswerChoice): Promise<Ask> {
  return post<Ask>(`/decisions/asks/${encodeURIComponent(askId)}/answer`, choice)
}

/** Recorded entries, plus the factory's decisions of the Pi session `origin` when given; newest first. */
export async function listDecided(origin: string | null = null): Promise<DecidedEntry[]> {
  const { entries } = await request<{ entries: DecidedEntry[] }>(`/decisions/decided${toQuery({ origin })}`)
  return entries
}

export async function recordDecided(entry: NewDecidedEntry): Promise<DecidedEntry> {
  return post<DecidedEntry>("/decisions/decided", entry)
}

/** Stores the overrule, then delivers it to the decider. 409 once overruled. */
export async function overruleDecided(overrule: OverruleRequest): Promise<DecidedEntry> {
  return post<DecidedEntry>("/decisions/decided/overrule", overrule)
}
