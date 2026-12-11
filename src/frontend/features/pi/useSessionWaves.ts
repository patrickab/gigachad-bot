// The data of a Pi session's factory panel. Consumes the core's `waves.list {origin}`, `tasks.list` and `decisions.list`,
// provides `useSessionWaves`: the session's waves, tree (header and `now`/`plans`/`history` groups), agents, orchestrators
// and plans as the factory answered them.
// - Every `waves.list` answer, read or stored, passes `parseFactoryAnswer` (contract factory-answer-parser): a read that fails
//   it is the panel's `error`, a stored one (e.g. the old flat tree shape) is dropped and its entry removed, never shown
import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { callFactory } from "@/lib/backend/api"
import { concernsFactory, type FactoryTask, type FactoryTree, type FactoryWaveList } from "@/lib/domain/factory"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import { parseFactoryAnswer } from "@/lib/domain/factoryAnswers"
import { observePiSocket } from "./piSocket"
import { factoryCard, type FactoryCard } from "./factoryCard"

/** A ruling the supervisor gave in this session, from `decisions.list`. */
export interface FactoryDecision { at: string; key?: string; answers?: string; card: FactoryCard }

/** The notice key a decision answers: the one place it is read (the decision's own `key` is never a notice key). */
export function decisionAnswers(decision: FactoryDecision): string | undefined {
  return decision.answers ?? decision.card.answers
}

/** The decisions of a `decisions.list` answer, each card validated by `factoryCard`; malformed entries are dropped. */
function validDecisions(listed: unknown): FactoryDecision[] {
  if (!Array.isArray(listed)) return []
  return listed.flatMap((entry: unknown) => {
    if (typeof entry !== "object" || entry === null) return []
    const card = factoryCard({ card: (entry as { card?: unknown }).card })
    return card ? [{ ...(entry as FactoryDecision), card }] : []
  })
}

/** The coder model of a task by task id, without its provider. */
export type TaskModels = Record<string, string>

/** Each task's coder model (`provider/model` shown as `model`); a task without one is left out. */
export function taskModels(tasks: readonly FactoryTask[]): TaskModels {
  const models: TaskModels = {}
  for (const task of tasks) {
    const model = task.settings?.models.coder
    if (model) models[task.id] = model.slice(model.lastIndexOf("/") + 1)
  }
  return models
}

/** The factory's part of a session's panel. */
export type SessionFactory = Omit<FactoryWaveList, "tree" | "agents" | "brainstorm"> & {
  /** Null until a read answered and nothing is stored. */
  tree: FactoryWaveList["tree"] | null
  /** Null with `tree`. */
  agents: FactoryWaveList["agents"] | null
  models: TaskModels
  /** Null until `decisions.list` answered. */
  decisions: FactoryDecision[] | null
  /** The repository and store of the session's brainstorm; a factory session iff not null. */
  brainstorm: BrainstormRef | null
  /** Why the last `waves.list` read failed or was refused, null after a good one; the list shown is then the last good one. */
  error: string | null
  /** Read `waves.list` again now, e.g. after the owner opened the brainstorm. */
  refresh: () => void
}

const storeKey = (sessionId: string) => `gigachad:session-waves:${sessionId}`

/** Whether any of the tree's groups holds a row. */
export const hasTreeRows = (tree: FactoryTree): boolean => tree.now.length > 0 || tree.plans.length > 0 || tree.history.length > 0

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

function storeWaveList(sessionId: string, answer: FactoryWaveList): void {
  try {
    const isEmpty = answer.waves.length === 0 && !hasTreeRows(answer.tree) && !answer.brainstorm
    if (isEmpty) localStorage.removeItem(storeKey(sessionId))
    else localStorage.setItem(storeKey(sessionId), JSON.stringify(answer))
  } catch {
    // A full or unavailable store only costs the early display.
  }
}

const describeFailure = (cause: unknown) => (cause instanceof Error ? cause.message : String(cause))

const NO_LIST = { waves: [], orchestrators: [], plans: [], tree: null, agents: null, brainstorm: null }

/**
 * The factory's part of session `sessionId`: the factory selects its waves and builds tree, agents, orchestrators and plans.
 *
 * - Read on mount, and again on pi-host's `sessions_changed` notice of a factory path and on a reopened socket
 * - Until the first read answers, the answer this browser last stored for the session (`localStorage`)
 * - A failed read, or one the parser rejects, keeps the last answer and is reported in `error` and with `console.error`
 * - `models`: the coder model of each task by task id, from `tasks.list` of each repository the session has waves in
 */
export function useSessionWaves(sessionId: string): SessionFactory {
  const [decisions, setDecisions] = useState<FactoryDecision[] | null>(null)
  const [answered, setAnswered] = useState<{ sessionId: string; list: FactoryWaveList } | null>(null)
  const [error, setError] = useState<{ sessionId: string; message: string } | null>(null)
  const [models, setModels] = useState<TaskModels>({})
  const readRef = useRef<() => void>(() => {})
  const refresh = useCallback(() => readRef.current(), [])
  useEffect(() => {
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
          const repos = [...new Set(answer.waves.map((wave) => wave.repo))]
          Promise.all(repos.map((repo) => callFactory<{ tasks: FactoryTask[] }>("tasks.list", { repo }))).then(
            (listed) => { if (current()) setModels(taskModels(listed.flatMap((answer) => answer.tasks ?? []))) },
            (cause: unknown) => console.error("tasks.list failed", cause),
          )
        },
        (cause: unknown) => {
          if (!current()) return
          console.error("waves.list failed", cause)
          setError({ sessionId, message: `waves.list failed: ${describeFailure(cause)}` })
        },
      )
      callFactory<{ decisions?: unknown }>("decisions.list", { origin: sessionId }).then(
        (answer) => { if (current()) setDecisions(validDecisions(answer.decisions)) },
        (cause: unknown) => { if (current()) console.error("decisions.list failed", cause) },
      )
    }
    readRef.current = read
    read()
    const stop = observePiSocket({ onHostEvent: (event) => { if (concernsFactory(event)) read() }, onOpen: read }, { hold: true })
    return () => {
      cancelled = true
      stop()
    }
  }, [sessionId])
  return useMemo(() => {
    const list = answered?.sessionId === sessionId ? answered.list : storedWaveList(sessionId)
    const { waves, orchestrators, plans, tree, agents, brainstorm } = list ?? NO_LIST
    const brainstormRef = brainstorm ? { repo: brainstorm.repo, store: brainstorm.store } : null
    return { waves, orchestrators, plans, tree, agents, models, decisions, brainstorm: brainstormRef, error: error?.sessionId === sessionId ? error.message : null, refresh }
  }, [answered, sessionId, models, decisions, error, refresh])
}
