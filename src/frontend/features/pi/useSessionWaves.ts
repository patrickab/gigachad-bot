// The data of a factory session's panel (a Pi session or an agent thread, by its id as the factory's origin). Consumes the core's `waves.list {origin, brief}` through `useFactoryRead`,
// provides `useSessionWaves`: the session's waves, tree (header and `now`/`plans`/`history` groups), agents, orchestrators
// and plans as the factory answered them.
// - Every hook of one session shares one read, one answer and one failure (contract factory-read-client)
// - A stored answer passes `parseFactoryAnswer` (contract factory-answer-parser) again: one an older build wrote in another
//   shape is dropped and its entry removed, never shown
// - The stored answers are a cache bounded in count and size: one answer can reach megabytes, and an unbounded cache
//   filled `localStorage` until drafts and other state could no longer be stored
import { useCallback, useEffect, useMemo } from "react"
import { useFactoryRead } from "@/hooks/useFactoryRead"
import { readStorage, removeStorageUnder, writeStorage } from "@/lib/storage"
import { type FactoryAgentRow, type FactoryTree, type FactoryWaveList } from "@/lib/domain/factory"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import { parseFactoryAnswer } from "@/lib/domain/factoryAnswers"

/** The coder model of a task by task id, without its provider. */
export type TaskModels = Record<string, string>

/** Each task's coder model (`provider/model` shown as `model`) from its coder's launch; a task without one is left out. */
export function taskModels(rows: readonly FactoryAgentRow[]): TaskModels {
  const models: TaskModels = {}
  for (const { type, task, agent } of rows) {
    const isLaunchedCoder = type === "coder" && task !== null && agent !== null
    if (isLaunchedCoder) models[task] = agent.model.slice(agent.model.lastIndexOf("/") + 1)
  }
  return models
}

/** The factory's part of a session's panel. */
export type SessionFactory = Omit<FactoryWaveList, "version" | "tree" | "agents" | "brainstorm" | "brainstormRef"> & {
  /** Null until a read answered and nothing is stored. */
  tree: FactoryWaveList["tree"] | null
  /** Null with `tree`. */
  agents: FactoryWaveList["agents"] | null
  models: TaskModels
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

/** Whether any of the tree's groups holds a row. */
const hasTreeRows = (tree: FactoryTree): boolean => tree.now.length > 0 || tree.plans.length > 0 || tree.history.length > 0

/**
 * The session's `waves.list` answer as last read in this browser: shown until the first read answers (it takes seconds).
 * One the parser rejects is removed from the store.
 */
function storedWaveList(sessionId: string): FactoryWaveList | null {
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(storeKey(sessionId)) ?? "null")
    if (stored === null) return null
    const parsed = parseFactoryAnswer("waves.list", stored)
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
function storeWaveList(sessionId: string, answer: FactoryWaveList): void {
  const isEmpty = answer.waves.length === 0 && !hasTreeRows(answer.tree) && !answer.brainstormRef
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
const storedAnswers = new WeakSet<FactoryWaveList>()

function storeWaveListOnce(sessionId: string, answer: FactoryWaveList): void {
  if (storedAnswers.has(answer)) return
  storedAnswers.add(answer)
  storeWaveList(sessionId, answer)
}

/** `error` naming the failed action, as the parser's problem line already does. */
const namedReadError = (error: string): string => (error.startsWith("waves.list: ") ? error : `waves.list failed: ${error}`)

const NO_LIST = { waves: [], orchestrators: [], plans: [], tree: null, agents: null, brainstormRef: null }

/**
 * The factory's part of session `sessionId`: the factory selects its waves and builds tree, agents, orchestrators and plans.
 *
 * - A null `sessionId` reads nothing and answers no list (`tree` null), e.g. a thread without an original Pi session
 * - Kept current while the app tab is in front and the page is visible, also with the panel closed: the top bar shows it too
 * - Until the first read answers, the answer this browser last stored for the session (`localStorage`)
 * - A failed read, or one the parser rejects, keeps the last answer and is reported in `error`
 * - `models`: the coder model of each task by task id, from the launches of the answer's coder agents (`agents.rows`)
 */
export function useSessionWaves(sessionId: string | null): SessionFactory {
  const { answer, error, refresh: readAgain } = useFactoryRead("waves.list", sessionId === null ? null : { origin: sessionId, brief: true })
  const refresh = useCallback(() => { void readAgain() }, [readAgain])
  useEffect(() => {
    if (sessionId !== null && answer !== undefined) storeWaveListOnce(sessionId, answer)
  }, [sessionId, answer])
  const list = useMemo(
    () => answer ?? (sessionId === null ? null : storedWaveList(sessionId)) ?? NO_LIST,
    [answer, sessionId],
  )
  return useMemo(() => {
    const { waves, orchestrators, plans, tree, agents, brainstormRef } = list
    const models = taskModels(agents?.rows ?? [])
    return {
      waves, orchestrators, plans, tree, agents, models, brainstorm: brainstormRef,
      error: error === null ? null : namedReadError(error),
      refresh,
    }
  }, [list, error, refresh])
}
