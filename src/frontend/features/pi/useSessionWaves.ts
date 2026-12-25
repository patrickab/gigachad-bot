// What a factory session's top bar, panel and phone view show (a Pi session or an agent thread, by its id as the factory's origin).
// Consumes the core's `waves.list {origin, parts}` through `useFactoryRead`, provides `useSessionWaves`: the session's waves as
// rows, its active agents, its cost and its brainstorm, as the factory answered them.
// - It asks only for these parts: the full answer of a long session is megabytes, and it is read again on every notice
// - Every hook of one session shares one read, one answer and one failure (contract factory-read-client)
// - A stored answer passes `parseFactoryAnswer` (contract factory-answer-parser) again: one an older build wrote in another
//   shape is dropped and its entry removed, never shown
// - The stored answers are a cache bounded in count and size: an unbounded one filled `localStorage` until drafts and other
//   state could no longer be stored
import { useCallback, useEffect, useMemo } from "react"
import type { WavesListPart } from "agent-factory/answers"
import { useFactoryRead } from "@/hooks/useFactoryRead"
import { readStorage, removeStorageUnder, writeStorage } from "@/lib/storage"
import type { FactoryAgentRow, FactoryWaveListParts, FactoryWaveRow } from "@/lib/domain/factory"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import { parseFactoryAnswer } from "@/lib/domain/factoryAnswers"

/** The parts of `waves.list` a session's readers show. */
const SESSION_PARTS = ["waveRows", "activeAgents", "cost", "brainstormRef"] as const satisfies readonly WavesListPart[]

/** The factory's part of a session's panel. */
export interface SessionFactory {
  waves: FactoryWaveRow[]
  activeAgents: FactoryAgentRow[]
  /** What the factory ran for the session cost in dollars, null while unknown. */
  cost: number | null
  /** A read answered or a stored answer shows. */
  isRead: boolean
  /** The repository and store of the session's brainstorm; a factory session iff not null. */
  brainstorm: BrainstormRef | null
  /** Why the last `waves.list` read failed or was refused, null after a good one; the list shown is then the last good one. */
  error: string | null
  /** Read `waves.list` again now, e.g. after the owner opened the brainstorm. */
  refresh: () => void
}

const STORE_PREFIX = "gigachad:session-waves:"
const storeKey = (sessionId: string) => `${STORE_PREFIX}${sessionId}`
/** The ids of the sessions whose answers are stored, most recently stored first. */
const RECENT_SESSIONS_KEY = "gigachad:session-waves-recent"
/** Answers stored at most: those of the sessions stored most recently. */
export const MAX_STORED_SESSIONS = 3
/** A longer serialized answer is not stored: it would take a large share of `localStorage`'s quota. */
export const MAX_STORED_ANSWER_CHARS = 500_000

/**
 * The session's `waves.list` answer as last read in this browser: shown until the first read answers (it takes seconds).
 * One the parser rejects is removed from the store.
 */
function storedWaveList(sessionId: string): FactoryWaveListParts | null {
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(storeKey(sessionId)) ?? "null")
    if (stored === null) return null
    const parsed = parseFactoryAnswer("waves.list", stored, SESSION_PARTS)
    if (parsed.ok) return parsed.answer
    console.error(`Stored ${parsed.problem}`, stored)
    localStorage.removeItem(storeKey(sessionId))
    return null
  } catch {
    // No store (server render, a blocked store) or a broken entry: nothing to show early.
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

/** Store `answer` for the early display; keep only the newest sessions' answers and drop every other one. */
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

/** The answers stored already: every hook of a session gets the same one. */
const storedAnswers = new WeakSet<FactoryWaveListParts>()

function storeWaveListOnce(sessionId: string, answer: FactoryWaveListParts): void {
  if (storedAnswers.has(answer)) return
  storedAnswers.add(answer)
  storeWaveList(sessionId, answer)
}

/** `error` naming the failed action, as the parser's problem line already does. */
const namedReadError = (error: string): string => (error.startsWith("waves.list: ") ? error : `waves.list failed: ${error}`)

const NO_WAVES: FactoryWaveRow[] = []
const NO_AGENTS: FactoryAgentRow[] = []

/**
 * The factory's part of session `sessionId`, as the factory selected and computed it.
 *
 * - A null `sessionId` reads nothing (`isRead` false), e.g. a thread without an original Pi session
 * - Kept current while the app tab is in front and the page is visible, also with the panel closed: the top bar shows it too
 * - Until the first read answers, the answer this browser last stored for the session (`localStorage`)
 * - A failed read, or one the parser rejects, keeps the last answer and is reported in `error`
 */
export function useSessionWaves(sessionId: string | null): SessionFactory {
  const { answer, error, refresh: readAgain } = useFactoryRead("waves.list", sessionId === null ? null : { origin: sessionId, parts: SESSION_PARTS })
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
