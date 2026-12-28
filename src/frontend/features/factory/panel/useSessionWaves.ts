// The factory's part of a session: its waves, active agents, cost and brainstorm. The last sessions' answers are kept in this
// browser and show until the first read answers, which takes seconds.
import { useCallback, useEffect, useMemo } from "react"
import { useFactoryRead } from "@/hooks/useFactoryRead"
import { FACTORY_VIEWS, SESSION_WAVE_PARTS } from "@/lib/client"
import { readStorage, removeStorageUnder, writeStorage } from "@/lib/storage"
import type { FactoryAgentRow, FactoryWaveListParts, FactoryWaveRow } from "@/lib/domain/factory"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import { parseFactoryAnswer } from "@/lib/domain/factoryAnswers"

export interface SessionFactory {
  waves: FactoryWaveRow[]
  activeAgents: FactoryAgentRow[]
  /** In dollars, null while unknown. */
  cost: number | null
  /** A read answered or a stored answer shows. */
  isRead: boolean
  /** Not null exactly for a factory session. */
  brainstorm: BrainstormRef | null
  /** Why the last read failed; the last good answer then stays. */
  error: string | null
  refresh: () => void
}

const STORE_PREFIX = "gigachad:session-waves:"
const storeKey = (sessionId: string) => `${STORE_PREFIX}${sessionId}`
/** Holds the ids of the sessions whose answers are stored, the last stored first. */
const RECENT_SESSIONS_KEY = "gigachad:session-waves-recent"
// Both bounds keep `localStorage` free for drafts and other state
export const MAX_STORED_SESSIONS = 3
export const MAX_STORED_ANSWER_CHARS = 500_000

/** The session's last answer in this browser; one that an older build stored in another shape is removed. */
function storedWaveList(sessionId: string): FactoryWaveListParts | null {
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(storeKey(sessionId)) ?? "null")
    if (stored === null) return null
    const parsed = parseFactoryAnswer("waves.list", stored, SESSION_WAVE_PARTS)
    if (parsed.ok) return parsed.answer
    console.error(`Stored ${parsed.problem}`, stored)
    localStorage.removeItem(storeKey(sessionId))
    return null
  } catch {
    // No store (server render, a blocked store) or a broken entry
    return null
  }
}

function recentSessions(): string[] {
  try {
    const recent: unknown = JSON.parse(readStorage(RECENT_SESSIONS_KEY) ?? "[]")
    return Array.isArray(recent) ? recent.filter((id): id is string => typeof id === "string") : []
  } catch {
    return []
  }
}

/** Stores `answer` and drops what is beyond the bounds; an answer without content is not stored. */
function storeWaveList(sessionId: string, answer: FactoryWaveListParts): void {
  const isEmpty = !answer.waveRows?.length && !answer.activeAgents?.length && !answer.cost && !answer.brainstormRef
  const serialized = isEmpty ? "" : JSON.stringify(answer)
  const isStorable = !isEmpty && serialized.length <= MAX_STORED_ANSWER_CHARS
  const others = recentSessions().filter((id) => id !== sessionId)
  const recent = (isStorable ? [sessionId, ...others] : others).slice(0, MAX_STORED_SESSIONS)
  writeStorage(RECENT_SESSIONS_KEY, JSON.stringify(recent))
  // Drop first, so the new answer finds room; a write that still fails only costs the early display
  removeStorageUnder(STORE_PREFIX, new Set(recent.map(storeKey)))
  if (isStorable) writeStorage(storeKey(sessionId), serialized)
}

/** Every hook of a session gets the same answer. */
const storedAnswers = new WeakSet<FactoryWaveListParts>()

function storeWaveListOnce(sessionId: string, answer: FactoryWaveListParts): void {
  if (storedAnswers.has(answer)) return
  storedAnswers.add(answer)
  storeWaveList(sessionId, answer)
}

/** `error` with the failed action's name, which a parser's message already has. */
const namedReadError = (error: string): string => (error.startsWith("waves.list: ") ? error : `waves.list failed: ${error}`)

const NO_WAVES: FactoryWaveRow[] = []
const NO_AGENTS: FactoryAgentRow[] = []

/** The factory's part of session `sessionId`, kept current while its tab shows; null, e.g. for a thread without a Pi session, reads nothing. */
export function useSessionWaves(sessionId: string | null): SessionFactory {
  const { answer, error, refresh: readAgain } = useFactoryRead(sessionId === null ? null : FACTORY_VIEWS.sessionWork.waves(sessionId))
  const refresh = useCallback(() => { void readAgain() }, [readAgain])
  useEffect(() => {
    if (sessionId !== null && answer !== undefined) storeWaveListOnce(sessionId, answer)
  }, [sessionId, answer])
  const list = useMemo(() => answer ?? (sessionId === null ? null : storedWaveList(sessionId)), [answer, sessionId])
  return useMemo(() => ({
    waves: list?.waveRows ?? NO_WAVES,
    activeAgents: list?.activeAgents ?? NO_AGENTS,
    cost: list?.cost ?? null,
    brainstorm: list?.brainstormRef ?? null,
    isRead: list !== null,
    error: error === null ? null : namedReadError(error),
    refresh,
  }), [list, error, refresh])
}
