// A factory agent's floating window, opened by its handle `<role>:<id>` (contract agent-window): first the agent's
// overview, then on request one of its sessions as a transcript, in the same window.
// - Overview by role: coder and documenter their task's brief and messages (`taskBrief`, with the task keys j k h l);
//   orchestrator, reviewer and architect the builders of ./factoryDetail; scout its concern and report
// - Session ids: the agent's row `sessionIds`; a task outside a wave has no row, its own `sessionId` stands in;
//   none: no "Open session"
// - While its agent works, an overview is loaded again on the slow fallback: only that tells that the agent stopped, which
//   ends the fallback reads of an open session
// - Trap: a task's repo comes from `tasks.get` (`useTaskRepo`): its wave's siblings and the brief need it
// - The window leads nowhere else: no route to the factory task page
// - Works with useFactoryTasks, useTaskTimeline and useTaskSession (the transcript, `TaskSession`)
"use client"

import { useEffect, useRef, useState, type ReactNode, type RefObject } from "react"
import { keyScopeOf } from "@/contexts/KeyScope"
import type { AgentRow } from "agent-factory/answers"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { callFactory, factoryRead, FACTORY_VIEWS } from "@/lib/client"
import { RUNNING_FALLBACK_MS, useFactoryNotices } from "@/hooks/useFactoryNotices"
import type { FactoryPlan, FactoryTask, FactoryWave, FactoryWaveDetail, FactoryWaveList } from "@/lib/domain/factory"
import { parseFactoryAnswer } from "@/lib/domain/factoryAnswers"
import { errorMessage } from "@/lib/utils"
import { taskBrief } from "./taskBrief"
import { TaskSession } from "./TaskSession"
import { orchestratorDetail, planDetail, reviewerDetail, scoutDetail, type FactoryScout } from "./factoryDetail"
import { taskRevision } from "./states"
import { useFactoryTask, useFactoryTasks, useTaskLastMessage, useTaskRepo } from "./useFactoryTasks"
import { useTaskSession } from "./useTaskSession"
import { useTaskTimeline } from "./useTaskTimeline"

/** Pixels one press of j or k scrolls. */
const SCROLL_STEP_PX = 80

/** What a window shows of an agent besides its overview: the session ids it may open, and whether it works now. */
interface AgentSessions {
  sessionIds: string[]
  isActive: boolean
}

/** The overview of an orchestrator, reviewer, architect or scout. */
interface AgentDetail extends AgentSessions {
  subject: string
  markdown: string
}

const NO_SESSIONS: AgentSessions = { sessionIds: [], isActive: false }

type Read<T> = { value: T } | { error: string } | null

/** Reads once per `key`; null while reading, a stale answer for a previous key is dropped. */
function useRead<T>(key: string, read: () => Promise<T>): Read<T> {
  const [result, setResult] = useState<{ key: string; read: Read<T> }>({ key, read: null })
  useEffect(() => {
    let isCurrent = true
    read().then(
      (value) => { if (isCurrent) setResult({ key, read: { value } }) },
      (cause: unknown) => { if (isCurrent) setResult({ key, read: { error: errorMessage(cause, "Could not load the agent") } }) },
    )
    return () => { isCurrent = false }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- `key` identifies the read
  }, [key])
  return result.key === key ? result.read : null
}

/** A fresh `waves.list` answer for `scope`, the whole history, through the shared read; a failed read throws its failure. */
async function readWaveList(scope: Record<string, string>): Promise<FactoryWaveList> {
  const read = factoryRead(FACTORY_VIEWS.agentWindow.waves(scope))
  await read.refresh()
  const failure = read.failure()
  if (failure !== null) throw failure
  // SAFETY: read without `parts`, so the parser found every part
  return read.resource.get() as FactoryWaveList
}

async function readPlan(store: string): Promise<FactoryPlan> {
  const value = await callFactory<unknown>("plans.get", { plan: store })
  const parsed = parseFactoryAnswer("plans.get", value)
  if (parsed.ok) return parsed.answer
  console.error(parsed.problem, value)
  throw new Error(parsed.problem)
}

/** The sessions of the row matching `isAgent`; none without such a row. */
function sessionsOf(rows: readonly AgentRow[], isAgent: (row: AgentRow) => boolean): AgentSessions {
  const row = rows.find(isAgent)
  return { sessionIds: row?.sessionIds ?? [], isActive: row?.active ?? false }
}

async function loadOrchestrator(handle: string, waveId: string): Promise<AgentDetail> {
  const list = await readWaveList({ id: waveId })
  const orchestrator = list.orchestrators.find((candidate) => candidate.wave === waveId)
  if (!orchestrator) throw new Error(`The factory lists no orchestrator of wave ${waveId}`)
  const sessions = sessionsOf(list.agents.rows, (row) => row.id === handle)
  return { subject: orchestrator.tag, markdown: orchestratorDetail(orchestrator), ...sessions }
}

async function loadReviewer(handle: string, waveId: string): Promise<AgentDetail> {
  const { wave, agents = [] } = await callFactory<{ wave: FactoryWaveDetail; agents?: AgentRow[] }>("waves.get", { id: waveId })
  const sessions = sessionsOf(agents, (row) => row.id === handle)
  return { subject: wave.tag, markdown: reviewerDetail(wave), ...sessions }
}

async function loadArchitect(handle: string, store: string): Promise<AgentDetail> {
  const [plan, list] = await Promise.all([readPlan(store), readWaveList({ plan: store })])
  const sessions = sessionsOf(list.agents.rows, (row) => row.id === handle)
  return { subject: store, markdown: planDetail(plan), ...sessions }
}

/** The `waves.list` scope whose agent rows hold a scout's row, by who sent it; null when none is known. */
async function scoutRowScope(scout: FactoryScout & { caller: { kind: string; id: string | null }; plan: string | null }): Promise<Record<string, string> | null> {
  const { kind, id } = scout.caller
  if (kind === "wave" && id) return { id }
  if (kind === "plan" && scout.plan) return { plan: scout.plan }
  if (kind === "session" && id) return { origin: id }
  if (kind !== "task" || !id) return null
  const task = await callFactory<FactoryTask>("tasks.get", { id })
  return task.wave ? { id: task.wave } : null
}

async function loadScout(handle: string, scoutId: string): Promise<AgentDetail> {
  const { scout } = await callFactory<{ scout: Parameters<typeof scoutRowScope>[0] }>("scouts.get", { id: scoutId })
  const scope = await scoutRowScope(scout)
  const rows = scope ? (await readWaveList(scope)).agents.rows : []
  const sessions = sessionsOf(rows, (row) => row.id === handle)
  return { subject: scout.concern, markdown: scoutDetail(scout), ...sessions }
}

const DETAIL_LOADERS = { orchestrator: loadOrchestrator, reviewer: loadReviewer, architect: loadArchitect, scout: loadScout }
type DetailRole = keyof typeof DETAIL_LOADERS
const TASK_AGENT_ROLES = ["coder", "documenter"] as const

const isDetailRole = (role: string): role is DetailRole => Object.hasOwn(DETAIL_LOADERS, role)
const isTaskRole = (role: string): boolean => (TASK_AGENT_ROLES as readonly string[]).includes(role)

/** The live transcript of session `sessionId`, read again on its news. */
function SessionView({ sessionId, isActive }: { sessionId: string; isActive: boolean }) {
  const session = useTaskSession(sessionId, isActive)
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {session.error && <ErrorText className="px-6 py-2">{session.error}</ErrorText>}
      <div className="min-h-0 flex-1"><TaskSession transcript={session.transcript} /></div>
    </div>
  )
}

const HEADER_BUTTON_CLASS = "shrink-0 rounded-lg px-2 py-1 text-ink-muted hover:bg-surface-elevated hover:text-ink"

/** The header's session controls: "Open session", one button per session when there are several (oldest first), "Overview" back. */
function SessionButtons({ sessionIds, shownSessionId, onShow }: { sessionIds: string[]; shownSessionId: string | null; onShow: (sessionId: string | null) => void }) {
  if (sessionIds.length === 0) return null
  const back = shownSessionId !== null && <button type="button" onClick={() => onShow(null)} className={HEADER_BUTTON_CLASS}>Overview</button>
  if (sessionIds.length === 1) return back || <button type="button" onClick={() => onShow(sessionIds[0])} className={HEADER_BUTTON_CLASS}>Open session</button>
  return (
    <>
      {back || <span className="shrink-0 text-ink-faint">Open session</span>}
      {sessionIds.map((sessionId, index) => (
        <button
          key={sessionId}
          type="button"
          title={sessionId}
          aria-label={`Open session ${index + 1} of ${sessionIds.length}`}
          aria-pressed={sessionId === shownSessionId}
          onClick={() => onShow(sessionId)}
          className={`${HEADER_BUTTON_CLASS} tabular-nums ${sessionId === shownSessionId ? "bg-surface-elevated text-ink" : ""}`}
        >
          {index + 1}
        </button>
      ))}
    </>
  )
}

/** The window's content: header, then the overview (scrolled by `scroller`) or the chosen session, then `footer`. */
function AgentFrame({ role, subject, badge, sessions, scroller, footer, children }: {
  role: string
  subject: string
  badge?: ReactNode
  sessions: AgentSessions
  scroller?: RefObject<HTMLDivElement | null>
  footer?: ReactNode
  children: ReactNode
}) {
  const [shownSessionId, setShownSessionId] = useState<string | null>(null)
  return (
    <>
      <header className="flex items-center gap-3 border-b border-divider/50 px-6 py-3 text-sm">
        <span className="shrink-0 font-mono text-ink-faint">{role}</span>
        <span className="min-w-0 flex-1 truncate font-medium text-ink">{subject}</span>
        {badge}
        <SessionButtons sessionIds={sessions.sessionIds} shownSessionId={shownSessionId} onShow={setShownSessionId} />
      </header>
      {shownSessionId !== null
        ? <SessionView key={shownSessionId} sessionId={shownSessionId} isActive={sessions.isActive} />
        : (
          <div ref={scroller} className="min-h-0 flex-1 overflow-y-auto scrollbar-thin">
            <article className="px-10 py-8 text-sm leading-relaxed text-ink">{children}</article>
          </div>
        )}
      {footer && <footer className="border-t border-divider/50 px-6 py-2 text-xs text-ink-faint">{footer}</footer>}
    </>
  )
}

/** An orchestrator, reviewer, architect or scout, loaded by its handle; a failed repeat keeps what is shown. */
function DetailAgent({ handle, role, id }: { handle: string; role: DetailRole; id: string }) {
  const [detail, setDetail] = useState<AgentDetail | null>(null)
  const [error, setError] = useState("")
  const load = async () => {
    try {
      setDetail(await DETAIL_LOADERS[role](handle, id))
      setError("")
    } catch (cause) {
      setError(errorMessage(cause, "Could not load the agent"))
    }
  }
  useFactoryNotices(load, { topics: [], fallbackMs: detail?.isActive ? RUNNING_FALLBACK_MS : null })
  return (
    <AgentFrame role={role} subject={detail?.subject ?? id.slice(0, 8)} sessions={detail ?? NO_SESSIONS}>
      {error && <ErrorText>{error}</ErrorText>}
      {detail ? <LaTeXMarkdown content={detail.markdown} /> : !error && <p className="text-ink-faint">Loading…</p>}
    </AgentFrame>
  )
}

/** The started tasks of the wave holding `taskId`, in declared order; just `taskId` when no wave holds it. */
function waveSiblings(waves: readonly FactoryWave[], taskId: string): string[] {
  const wave = waves.find((candidate) => candidate.tasks.some((task) => task.taskId === taskId))
  return wave ? wave.tasks.flatMap((task) => (task.taskId ? [task.taskId] : [])) : [taskId]
}

const TEXT_FIELD_SELECTOR = "input, textarea, select, [contenteditable]:not([contenteditable=false])"

/** Whether `element` is, or sits inside, a field that takes typed letters. */
function isInTextField(element: EventTarget | null): boolean {
  return element instanceof Element && element.closest(TEXT_FIELD_SELECTOR) !== null
}

/** The brief of `taskId`; `loadError` is why its task cannot be loaded, shown instead of loading forever. */
function Brief({ taskId, loadError }: { taskId: string; loadError: string | null }) {
  const task = useFactoryTask(taskId)
  const timeline = useTaskTimeline(taskId, task?.sessionId ?? "", task?.running ?? false)
  const { lastMessage, error: lastMessageError } = useTaskLastMessage(taskId, taskRevision(task))
  if (!task) return loadError ? <ErrorText>{loadError}</ErrorText> : <p className="text-ink-faint">Loading…</p>
  return (
    <>
      {timeline.error && <ErrorText>{timeline.error}</ErrorText>}
      {lastMessageError && <ErrorText>{lastMessageError}</ErrorText>}
      <LaTeXMarkdown outline content={taskBrief(task, lastMessage, timeline.entries)} />
    </>
  )
}

/** The sessions of task `task`'s coder or documenter: its wave's agent row; outside a wave the task's own `sessionId`. */
function useTaskSessions(task: FactoryTask | undefined): AgentSessions {
  const ownSession: AgentSessions = task?.sessionId ? { sessionIds: [task.sessionId], isActive: task.running } : NO_SESSIONS
  const waveId = task?.wave ?? null
  const read = useRead(`${task?.id ?? ""}|${waveId ?? ""}|${taskRevision(task)}`, async () => {
    if (!task || !waveId) return ownSession
    const list = await readWaveList({ id: waveId })
    const isTaskAgent = (row: AgentRow) => row.task === task.id && isTaskRole(row.type)
    return { ...sessionsOf(list.agents.rows, isTaskAgent), isActive: task.running }
  })
  const isWaveTask = waveId !== null
  if (read !== null && "value" in read) return read.value
  return isWaveTask ? NO_SESSIONS : ownSession
}

/**
 * A coder's or documenter's task in repo `repo`: its brief, final message and messages.
 *
 * - Keys: j up, k down, h and l the previous and next started task of its wave
 */
function TaskAgent({ role, taskId, repo }: { role: string; taskId: string; repo: string }) {
  const { waves, error: listError } = useFactoryTasks(repo)
  const [shownId, setShownId] = useState(taskId)
  const scroller = useRef<HTMLDivElement>(null)
  const task = useFactoryTask(shownId)
  const sessions = useTaskSessions(task)
  const siblings = waveSiblings(waves, shownId)
  const waveTask = waves.flatMap((wave) => wave.tasks).find((candidate) => candidate.taskId === shownId)
  const position = siblings.indexOf(shownId)

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.metaKey || event.ctrlKey || event.altKey || keyScopeOf(event.target) !== null) return
      if (isInTextField(event.target) || isInTextField(document.activeElement)) return
      const step = { h: -1, l: 1 }[event.key]
      const scroll = { j: -SCROLL_STEP_PX, k: SCROLL_STEP_PX }[event.key]
      if (scroll !== undefined) scroller.current?.scrollBy({ top: scroll })
      const next = step === undefined ? undefined : siblings[position + step]
      if (next !== undefined) setShownId(next)
      if (scroll !== undefined || step !== undefined) event.preventDefault()
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [siblings, position])

  const badge = <>
    {waveTask && <span className="shrink-0 max-w-full break-all font-mono text-ink-muted">{waveTask.key}</span>}
    {siblings.length > 1 && <span className="shrink-0 tabular-nums text-ink-faint">task {position + 1}/{siblings.length}</span>}
  </>
  return (
    <AgentFrame
      key={shownId}
      role={waveTask?.role ?? role}
      subject={task?.title ?? shownId.slice(0, 8)}
      badge={badge}
      sessions={sessions}
      scroller={scroller}
      footer="j k scroll · h l task · Esc closes"
    >
      <Brief taskId={shownId} loadError={listError} />
    </AgentFrame>
  )
}

/** Waits for the task's repo (`tasks.get`), then shows the task; the core's refusal shows as the error. */
function TaskAgentOfHandle({ role, taskId }: { role: string; taskId: string }) {
  const location = useTaskRepo(taskId)
  if (location.repo !== null) return <TaskAgent role={role} taskId={taskId} repo={location.repo} />
  const body = location.error ? <ErrorText>{location.error}</ErrorText> : <p className="text-ink-faint">Loading…</p>
  return <AgentFrame role={role} subject={taskId.slice(0, 8)} sessions={NO_SESSIONS}>{body}</AgentFrame>
}

function AgentBody({ handle }: { handle: string }) {
  const separator = handle.indexOf(":")
  const role = handle.slice(0, separator)
  const id = handle.slice(separator + 1)
  if (separator > 0 && id && isTaskRole(role)) return <TaskAgentOfHandle role={role} taskId={id} />
  if (separator > 0 && id && isDetailRole(role)) return <DetailAgent handle={handle} role={role} id={id} />
  return <AgentFrame role="agent" subject={handle} sessions={NO_SESSIONS}><ErrorText>Not an agent handle: {handle}</ErrorText></AgentFrame>
}

/** The agent `handle` in a floating window; Escape and a click on the backdrop call `onClose`. Key it by `handle`. */
export function AgentWindow({ handle, onClose }: { handle: string; onClose: () => void }) {
  return (
    <FloatingWindow onClose={onClose} label="Agent" panelClassName="max-w-3xl">
      <AgentBody handle={handle} />
    </FloatingWindow>
  )
}
