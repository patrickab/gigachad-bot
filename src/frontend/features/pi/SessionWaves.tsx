"use client"

import { useEffect, useMemo, useState } from "react"
import { createPortal } from "react-dom"
import { Disclosure } from "@/components/ui/Disclosure"
import { ResizeEdges, useResizableWidth, type ResizableWidth } from "@/components/ui/columnResize"
import { leadOf, outlineOfWaves, type OutlineColumns, type OutlineFact, type OutlineMark, type OutlineRow, type OutlineTone } from "./waveOutline"
import { useNowMs } from "@/hooks/useNowMs"
import { callFactory } from "@/lib/backend/api"
import { concernsFactory, type FactoryAdvisor, type FactoryTask, type FactoryWave } from "@/lib/domain/factory"
import { cn } from "@/lib/utils"
import { observePiSocket } from "./piSocket"
import { factoryCard, type FactoryCard } from "./factoryCard"
import { AdvisorWindow } from "./AdvisorWindow"

/** A ruling the supervisor gave in this session, from `decisions.list`. */
export interface FactoryDecision { at: string; key?: string; answers?: string; card: FactoryCard }

/** The notice key a decision answers: the one place it is read (the decision's own `key` is never a notice key). */
function decisionAnswers(decision: FactoryDecision): string | undefined {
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

/** The widget's dragged width, one for every session; the default is the composer's width. */
const WIDGET_WIDTH: ResizableWidth = {
  storageKey: "gigachad:session-waves-width",
  boxSelector: "[data-session-waves]",
  defaultPx: 672,
  minPx: 320,
}

const RESTING = new Set(["merged", "cancelled"])

const storeKey = (sessionId: string) => `gigachad:session-waves:${sessionId}`

/** The session's waves as last read in this browser: shown until the first read answers (`waves.list` takes seconds). */
function storedWaves(sessionId: string): FactoryWave[] {
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(storeKey(sessionId)) ?? "[]")
    return Array.isArray(stored) ? (stored as FactoryWave[]) : []
  } catch {
    // No store (server render, a blocked store) or a broken entry: nothing to show early.
    return []
  }
}

function storeWaves(sessionId: string, waves: readonly FactoryWave[]): void {
  try {
    if (waves.length === 0) localStorage.removeItem(storeKey(sessionId))
    else localStorage.setItem(storeKey(sessionId), JSON.stringify(waves))
  } catch {
    // A full or unavailable store only costs the early display.
  }
}

/** The coder model of a task by task id, without its provider. */
export type TaskModels = Record<string, string>

/** Each task's coder model (`provider/model` shown as `model`); a task without one is left out. */
export function taskModels(tasks: readonly FactoryTask[]): TaskModels {
  const models: TaskModels = {}
  for (const task of tasks) {
    const model = task.settings?.models.big
    if (model) models[task.id] = model.slice(model.lastIndexOf("/") + 1)
  }
  return models
}

/** The waves session `sessionId` declared (`origin`). */
export function sessionWaves(waves: readonly FactoryWave[], sessionId: string): FactoryWave[] {
  return waves.filter((wave) => wave.origin === sessionId)
}

/** The advisors of the plans `waves` belong to, in the given order. */
export function sessionAdvisors(advisors: readonly FactoryAdvisor[], waves: readonly FactoryWave[]): FactoryAdvisor[] {
  const plans = new Set(waves.map((wave) => wave.plan))
  return advisors.filter((advisor) => plans.has(advisor.plan))
}

const NO_ADVISORS: FactoryAdvisor[] = []

/**
 * The waves session `sessionId` declared, in whatever repository, from the core's `waves.list` without a repo.
 *
 * - Read on mount, and again on pi-host's `sessions_changed` notice of a factory path and on a reopened socket, as the board does
 * - Until the first read answers, the session's waves as this browser last read them (`localStorage`)
 * - A failed read keeps the last list and is reported with `console.error`
 * - `models`: the coder model of each task by task id, from `tasks.list` of each repository the session has waves in
 * - `advisors`: the advisors of the plans of the session's waves, from the same `waves.list` answer; none until it answers
 *   and from an older factory. Not stored
 * - `factoryCost`: what the factory spent for the session (`sessions.cost`: waves, tasks, planners, scouts), null until
 *   it answers and from an older factory
 */
export function useSessionWaves(sessionId: string): { waves: FactoryWave[]; advisors: FactoryAdvisor[]; models: TaskModels; decisions: FactoryDecision[] | null; factoryCost: number | null } {
  const [decisions, setDecisions] = useState<FactoryDecision[] | null>(null)
  const [factoryCost, setFactoryCost] = useState<{ sessionId: string; cost: number } | null>(null)
  const [answered, setAnswered] = useState<{ sessionId: string; waves: FactoryWave[]; advisors: FactoryAdvisor[] } | null>(null)
  const [models, setModels] = useState<TaskModels>({})
  useEffect(() => {
    let cancelled = false
    let latest = 0
    const read = () => {
      const call = ++latest
      const current = () => !cancelled && call === latest
      callFactory<{ waves: FactoryWave[]; advisors?: FactoryAdvisor[] }>("waves.list", {}).then(
        (answer) => {
          if (!current()) return
          const own = sessionWaves(answer.waves, sessionId)
          setAnswered({ sessionId, waves: own, advisors: sessionAdvisors(answer.advisors ?? [], own) })
          storeWaves(sessionId, own)
          const repos = [...new Set(own.map((wave) => wave.repo))]
          Promise.all(repos.map((repo) => callFactory<{ tasks: FactoryTask[] }>("tasks.list", { repo }))).then(
            (listed) => { if (current()) setModels(taskModels(listed.flatMap((answer) => answer.tasks ?? []))) },
            (cause: unknown) => console.error("tasks.list failed", cause),
          )
        },
        (cause: unknown) => { if (current()) console.error("waves.list failed", cause) },
      )
      callFactory<{ cost: number }>("sessions.cost", { origin: sessionId }).then(
        (answer) => { if (current()) setFactoryCost({ sessionId, cost: answer.cost }) },
        (cause: unknown) => { if (current()) console.error("sessions.cost failed", cause) },
      )
      callFactory<{ decisions?: unknown }>("decisions.list", { origin: sessionId }).then(
        (answer) => { if (current()) setDecisions(validDecisions(answer.decisions)) },
        (cause: unknown) => { if (current()) console.error("decisions.list failed", cause) },
      )
    }
    read()
    const stop = observePiSocket({ onHostEvent: (event) => { if (concernsFactory(event)) read() }, onOpen: read }, { hold: true })
    return () => {
      cancelled = true
      stop()
    }
  }, [sessionId])
  return useMemo(() => {
    const isCurrent = answered?.sessionId === sessionId
    return {
      waves: isCurrent ? answered.waves : storedWaves(sessionId),
      advisors: isCurrent ? answered.advisors : NO_ADVISORS,
      models,
      decisions,
      factoryCost: factoryCost?.sessionId === sessionId ? factoryCost.cost : null,
    }
  }, [answered, sessionId, models, decisions, factoryCost])
}

const TONE_CLASS: Record<OutlineTone, string> = { ink: "text-ink", muted: "text-ink-muted", faint: "text-ink-faint", warning: "text-warning", danger: "text-danger" }

const MARKS: Record<Exclude<OutlineMark, "working">, { glyph: string; className: string; label: string }> = {
  done: { glyph: "✓", className: "text-diff-added", label: "Done" },
  cancelled: { glyph: "✗", className: "text-ink-faint", label: "Cancelled" },
  attention: { glyph: "!", className: "text-warning", label: "Needs you" },
  question: { glyph: "?", className: "text-warning", label: "Open question" },
  failed: { glyph: "!", className: "text-danger", label: "Failed" },
  waiting: { glyph: "○", className: "text-ink-faint", label: "Waiting" },
}

/** A row's mark in a cell of one width: a turning ring while something works, else its glyph. */
function Mark({ mark }: { mark: OutlineMark }) {
  if (mark === "working") {
    return (
      <span role="img" aria-label="Working" className="flex w-3 shrink-0 justify-center">
        <span className="h-2 w-2 animate-spin rounded-full border border-ink-faint border-t-ink-muted motion-reduce:animate-none" />
      </span>
    )
  }
  const { glyph, className, label } = MARKS[mark]
  return <span role="img" aria-label={label} className={cn("w-3 shrink-0 text-center", className)}>{glyph}</span>
}

/** Facts on one quiet line, each after a dot. */
function Facts({ facts }: { facts: readonly OutlineFact[] }) {
  return (
    <span className="shrink-0 whitespace-pre tabular-nums">
      {facts.map((item, index) => (
        <span key={index}>
          <span className="text-ink-faint"> · </span>
          <span className={TONE_CLASS[item.tone]}>{item.text}</span>
        </span>
      ))}
    </span>
  )
}

const OUTLINE_ROW = "flex h-5 w-full min-w-0 items-center rounded text-left"
const INTERACTIVE = "hover:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"

/** One line of the tree: tree lines, mark, cost, context, time, model, label, title, facts. A row with rows below opens and closes them, a started task opens its task view, an advisor row its detail. */
/** A cell `width` characters wide (the outline is monospace), numbers right-aligned; none when the column is empty in every row. */
function Cell({ text, width, end = false, className }: { text: string; width: number; end?: boolean; className?: string }) {
  if (width === 0) return null
  return <span style={{ width: `${width}ch` }} className={cn("ml-2 shrink-0 whitespace-pre tabular-nums", end && "text-right", className)}>{text}</span>
}

function OutlineLine({ row, columns, onToggle, onOpenTask, onOpenAdvisor }: { row: OutlineRow; columns: OutlineColumns; onToggle: (id: string) => void; onOpenTask: (repo: string, taskId: string) => void; onOpenAdvisor: (plan: string) => void }) {
  const quiet = row.mark === "done" || row.mark === "cancelled" || row.mark === "waiting"
  const isAligned = row.mark !== null
  const labelClass = row.group ? "font-semibold text-ink" : quiet || row.mark === null ? "text-ink-muted" : "text-ink"
  const content = (
    <>
      <span aria-hidden="true" style={isAligned ? { width: `${columns.lead}ch` } : undefined} className="shrink-0 whitespace-pre text-ink-faint">{leadOf(row)}</span>
      {row.mark && <Mark mark={row.mark} />}
      {isAligned ? (
        <>
          <Cell text={row.cost} width={columns.cost} end className="text-warning" />
          <Cell text={row.context} width={columns.context} end className="text-ink-faint" />
          <Cell text={row.time} width={columns.time} end className="text-ink-faint" />
          <Cell text={row.model} width={columns.model} className="text-ink-faint" />
        </>
      ) : (
        row.cost && <span className="shrink-0 whitespace-pre tabular-nums"><span className="text-warning">{row.cost}</span><span className="text-ink-faint"> · </span></span>
      )}
      {isAligned && row.title ? <Cell text={row.label} width={columns.label} className={cn("truncate", labelClass)} /> : <span className={cn("shrink-0", row.mark && "ml-2", labelClass)}>{row.label}</span>}
      {row.title && <span className={cn("ml-3 min-w-0 truncate", quiet ? "text-ink-faint" : "text-ink-muted")}>{row.title}</span>}
      <Facts facts={row.facts} />
    </>
  )
  const { toggle, task, advisor } = row
  if (toggle !== null) return <li><button type="button" aria-expanded={row.open ?? false} onClick={() => onToggle(toggle)} className={cn(OUTLINE_ROW, INTERACTIVE)}>{content}</button></li>
  if (task !== null) return <li><button type="button" onClick={() => onOpenTask(task.repo, task.taskId)} className={cn(OUTLINE_ROW, INTERACTIVE)}>{content}</button></li>
  if (advisor !== null) return <li><button type="button" onClick={() => onOpenAdvisor(advisor)} className={cn(OUTLINE_ROW, INTERACTIVE)}>{content}</button></li>
  return <li className={OUTLINE_ROW}>{content}</li>
}

const ROW = "h-auto py-0.5"
const NO_MODELS: TaskModels = {}

/**
 * What the tab's transcript knows of its factory cards (`factoryRulings`), and its jump to a notice's card.
 * `revealNotice` reveals the notice's turn in this tab's transcript, collapsed or not yet mounted.
 */
export interface SessionCards {
  notices: ReadonlySet<string>
  revealNotice: (key: string) => void
}

const NO_CARDS: SessionCards = { notices: new Set(), revealNotice: () => {} }

/** The session's decisions, each jumping to the card it answers when that card is in this transcript. */
function DecisionsEntry({ decisions, cards }: { decisions: readonly FactoryDecision[]; cards: SessionCards }) {
  return (
    <li>
      <Disclosure summary={<span className="min-w-0 flex-1">Decisions · {decisions.length}</span>} summaryClassName={ROW}>
        <ul aria-label="Decisions" className="ml-5 flex flex-col">
          {decisions.map((decision, index) => {
            const target = decisionAnswers(decision)
            return (
              <li key={`${decision.at}-${index}`} className="flex items-center py-0.5">
                {target && cards.notices.has(target) ? (
                  <button type="button" onClick={() => cards.revealNotice(target)} className="min-w-0 flex-1 truncate text-left text-ink-muted hover:text-ink focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ink-faint">{decision.card.title}</button>
                ) : (
                  <span className="min-w-0 flex-1 truncate text-ink-muted">{decision.card.title}</span>
                )}
              </li>
            )
          })}
        </ul>
      </Disclosure>
    </li>
  )
}

/**
 * The factory waves a Pi session declared, pinned above the composer beside the subagent roster: one element that collapses to its header.
 *
 * - Header: `Factory`, the spend of all its waves, the coders and reviewers at work, `<n> active` (`<n> finished` without active waves).
 *   Open while a wave is active, collapsed otherwise
 * - Below, one row per advisor of the session's plans (`advisors`): what it does now and what waits for it; a click floats its
 *   detail (`AdvisorWindow`), kept current by each new read and gone once the advisor is no longer listed
 * - Then the waves as one tree (`outlineOfWaves`): tracks and milestones from the tags' prefixes, waves with their active stages,
 *   their tasks and scouts, a line each with its mark, cost, context, time and facts; `?` marks a task's open question.
 *   What needs the user comes first, what is finished stands behind one closed `<n> finished` row per group
 * - A click on a row opens or closes what is below it; one on a started task opens its task view (the coder's session, brief and
 *   handoff) through `onOpenTask`
 * - A `Decisions` entry lists `decisions`, each jumping to the card it answers through `cards.revealNotice`
 * - Renders nothing without waves and decisions
 * - Its width follows a drag on its left or right edge and is remembered across reloads
 */
export function SessionWaves({ waves, advisors = NO_ADVISORS, models = NO_MODELS, decisions = null, cards = NO_CARDS, onOpenTask }: {
  waves: FactoryWave[]
  advisors?: readonly FactoryAdvisor[]
  models?: TaskModels
  decisions?: readonly FactoryDecision[] | null
  cards?: SessionCards
  onOpenTask: (repo: string, taskId: string) => void
}) {
  const [toggled, setToggled] = useState<ReadonlySet<string>>(() => new Set())
  const [shownPlan, setShownPlan] = useState<string | null>(null)
  const now = useNowMs()
  const outline = useMemo(() => outlineOfWaves(waves, toggled, now, models, advisors), [waves, toggled, now, models, advisors])
  const active = waves.some((wave) => !RESTING.has(wave.stage))
  const shownAdvisor = advisors.find((advisor) => advisor.plan === shownPlan)
  const hasDecisions = !!decisions && decisions.length > 0
  const { width, startResize } = useResizableWidth(WIDGET_WIDTH)
  if (waves.length === 0 && !hasDecisions) return null
  const toggle = (id: string) => setToggled((ids) => {
    const next = new Set(ids)
    if (!next.delete(id)) next.add(id)
    return next
  })
  const header = (
    <span className="min-w-0 flex-1 truncate">
      <span className="text-ink">Factory</span>
      <Facts facts={outline.summary} />
    </span>
  )
  return (
    <div data-session-waves="" className="pointer-events-auto relative mx-auto mb-2 w-full rounded-xl bg-paper px-2" style={{ maxWidth: width }}>
      <ResizeEdges onResizeStart={startResize} />
      <section aria-label="Waves" className="flex max-h-[40vh] flex-col overflow-y-auto px-1 py-1.5 text-xs">
        <Disclosure key={active ? "active" : "finished"} summary={header} summaryClassName={ROW} defaultOpen={active}>
          <ul className="flex flex-col">
            {hasDecisions && <DecisionsEntry decisions={decisions} cards={cards} />}
          </ul>
          <ul aria-label="Waves" className="flex flex-col font-mono">
            {outline.rows.map((row) => <OutlineLine key={row.key} row={row} columns={outline.columns} onToggle={toggle} onOpenTask={onOpenTask} onOpenAdvisor={setShownPlan} />)}
          </ul>
        </Disclosure>
      </section>
      {/* Portaled: ComposerDock's transform would make the window's fixed backdrop relative to the dock. */}
      {shownAdvisor && createPortal(<AdvisorWindow advisor={shownAdvisor} onClose={() => setShownPlan(null)} />, document.body)}
    </div>
  )
}

/** The waves of session `sessionId`, read and shown. */
export function SessionWavesPanel({ sessionId, cards, onOpenTask }: { sessionId: string; cards?: SessionCards; onOpenTask: (repo: string, taskId: string) => void }) {
  const { waves, advisors, models, decisions } = useSessionWaves(sessionId)
  return <SessionWaves waves={waves} advisors={advisors} models={models} decisions={decisions} cards={cards} onOpenTask={onOpenTask} />
}
