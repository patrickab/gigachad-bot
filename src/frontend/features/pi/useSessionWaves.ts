// The data of a factory session's panel (a Pi session or an agent thread, by its id as the factory's origin). Consumes the core's `waves.list {origin}`,
// provides `useSessionWaves`: the session's waves, tree (header and `now`/`plans`/`history` groups), agents, orchestrators
// and plans as the factory answered them.
// - Every `waves.list` answer, read or stored, passes `parseFactoryAnswer` (contract factory-answer-parser): a read that fails
//   it is the panel's `error`, a stored one (e.g. the old flat tree shape) is dropped and its entry removed, never shown
// - The stored answers are a cache bounded in count and size: one answer can reach megabytes, and an unbounded cache
//   filled `localStorage` until drafts and other state could no longer be stored
import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { callFactory } from "@/lib/backend/api"
import { readStorage, removeStorageUnder, writeStorage } from "@/lib/storage"
import { observeFactoryChanges } from "@/lib/backend/factoryChanges"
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
export type SessionFactory = Omit<FactoryWaveList, "version" | "tree" | "agents" | "brainstorm"> & {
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
  const isEmpty = answer.waves.length === 0 && !hasTreeRows(answer.tree) && !answer.brainstorm
  const serialized = isEmpty ? "" : JSON.stringify(answer)
  const isStorable = !isEmpty && serialized.length <= MAX_STORED_ANSWER_CHARS
  const others = recentSessions().filter((id) => id !== sessionId)
  const recent = (isStorable ? [sessionId, ...others] : others).slice(0, MAX_STORED_SESSIONS)
  writeStorage(RECENT_SESSIONS_KEY, JSON.stringify(recent))
  // Drop first, so the new answer finds room; a write that still fails only costs the early display
  removeStorageUnder(STORE_PREFIX, new Set(recent.map(storeKey)))
  if (isStorable) writeStorage(storeKey(sessionId), serialized)
}

const describeFailure = (cause: unknown) => (cause instanceof Error ? cause.message : String(cause))

const NO_LIST = { waves: [], orchestrators: [], plans: [], tree: null, agents: null, brainstorm: null }

/**
 * The factory's part of session `sessionId`: the factory selects its waves and builds tree, agents, orchestrators and plans.
 *
 * - A null `sessionId` reads nothing and answers no list (`tree` null), e.g. a thread without an original Pi session
 * - Read on mount, and again on the backend's factory change notice and on a reopened notice socket
 * - Until the first read answers, the answer this browser last stored for the session (`localStorage`)
 * - A failed read, or one the parser rejects, keeps the last answer and is reported in `error` and with `console.error`
 * - `models`: the coder model of each task by task id, from the launches of the answer's coder agents (`agents.rows`)
 */
export function useSessionWaves(sessionId: string | null): SessionFactory {
  const [answered, setAnswered] = useState<{ sessionId: string; list: FactoryWaveList } | null>(null)
  const [error, setError] = useState<{ sessionId: string; message: string } | null>(null)
  const readRef = useRef<() => void>(() => {})
  const refresh = useCallback(() => readRef.current(), [])
  useEffect(() => {
    if (sessionId === null) return
    let cancelled = false
    let latest = 0
    const read = () => {
      const call = ++latest
      const current = () => !cancelled && call === latest
      callFactory<unknown>("waves.list", { origin: sessionId }).then(
        (value) => {
          if (!current()) return
          const parsed = parseFactoryAnswer("waves.list", value)
          if (!parsed.ok) {
            console.error(parsed.problem, value)
            setError({ sessionId, message: parsed.problem })
            return
          }
          const answer = parsed.answer
          setError(null)
          setAnswered({ sessionId, list: answer })
          storeWaveList(sessionId, answer)
        },
        (cause: unknown) => {
          if (!current()) return
          console.error("waves.list failed", cause)
          setError({ sessionId, message: `waves.list failed: ${describeFailure(cause)}` })
        },
      )
    }
    readRef.current = read
    read()
    const stop = observeFactoryChanges(read)
    return () => {
      cancelled = true
      stop()
    }
  }, [sessionId])
  return useMemo(() => {
    const storedList = sessionId === null ? null : storedWaveList(sessionId)
    const list = answered?.sessionId === sessionId ? answered.list : storedList
    const { waves, orchestrators, plans, tree, agents, brainstorm } = list ?? NO_LIST
    const brainstormRef = brainstorm ? { repo: brainstorm.repo, store: brainstorm.store } : null
    const models = taskModels(agents?.rows ?? [])
    return { waves, orchestrators, plans, tree, agents, models, brainstorm: brainstormRef, error: error?.sessionId === sessionId ? error.message : null, refresh }
  }, [answered, sessionId, error, refresh])
}
