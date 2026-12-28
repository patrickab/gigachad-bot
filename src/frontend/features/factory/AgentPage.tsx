// A factory agent's page, opened by its handle `<role>:<id>`: the agent's overview, and on request one of its sessions as a
// transcript in the same place.
"use client"

import { useEffect, useRef, useState, type KeyboardEvent, type ReactNode, type RefObject } from "react"
import type { AgentRow } from "agent-factory/answers"
import { LibraryPageHead } from "@/components/ui/Library"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { callFactory, factoryRead, FACTORY_VIEWS } from "@/lib/client"
import { RUNNING_FALLBACK_MS, useFactoryNotices } from "@/hooks/useFactoryNotices"
import type { FactoryTopic } from "@/lib/client"
import type { FactoryScout, FactoryTaskDetail, FactoryWaveDetail, FactoryWaveList } from "@/lib/domain/factory"
import { parseFactoryAnswer, type FactoryAnswers } from "@/lib/domain/factoryAnswers"
import { errorMessage } from "@/lib/utils"
import { taskBrief } from "./taskBrief"
import { TaskSession } from "./TaskSession"
import { orchestratorDetail, planDetail, reviewerDetail, scoutDetail } from "./factoryDetail"
import { taskRevision } from "./states"
import { useFactoryTasks, useOpenedDetail, useOpenedTask } from "./useFactoryTasks"
import { useTaskSession } from "./useTaskSession"
import { useTaskTimeline } from "./useTaskTimeline"

const SCROLL_STEP_PX = 80

interface AgentSessions {
  /** Oldest first. */
  sessionIds: string[]
  isActive: boolean
}

interface AgentDetail extends AgentSessions {
  subject: string
  markdown: string
}

const NO_SESSIONS: AgentSessions = { sessionIds: [], isActive: false }

/** The waves of `scope` as the factory has them now, the whole history. */
async function readWaveList(scope: Record<string, string>): Promise<FactoryWaveList> {
  const read = factoryRead(FACTORY_VIEWS.agentWindow.waves(scope))
  await read.refresh()
  const failure = read.failure()
  if (failure !== null) throw failure
  // SAFETY: read without `parts`, so the parser found every part
  return read.resource.get() as FactoryWaveList
}

/** The checked answer; throws the problem of one this frontend does not understand. */
async function readAnswer<Action extends "plans.get" | "scouts.get">(action: Action, params: Record<string, string>): Promise<FactoryAnswers[Action]> {
  const value = await callFactory<unknown>(action, params)
  const parsed = parseFactoryAnswer(action, value)
  if (parsed.ok) return parsed.answer
  console.error(parsed.problem, value)
  throw new Error(parsed.problem)
}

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
  const [plan, list] = await Promise.all([readAnswer("plans.get", { plan: store }), readWaveList({ plan: store })])
  const sessions = sessionsOf(list.agents.rows, (row) => row.id === handle)
  return { subject: store, markdown: planDetail(plan), ...sessions }
}

/** The `waves.list` scope whose agent rows hold the scout's, null when none does. */
async function scoutRowScope(scout: Pick<FactoryScout, "caller" | "plan">): Promise<Record<string, string> | null> {
  const { kind, id } = scout.caller
  if (kind === "wave" && id) return { id }
  if (kind === "plan" && scout.plan) return { plan: scout.plan }
  if (kind === "session" && id) return { origin: id }
  if (kind !== "task" || !id) return null
  const task = await callFactory<FactoryTaskDetail>("tasks.get", { id })
  return task.wave ? { id: task.wave } : null
}

async function loadScout(handle: string, scoutId: string): Promise<AgentDetail> {
  const { scout } = await readAnswer("scouts.get", { id: scoutId })
  const scope = await scoutRowScope(scout)
  const rows = scope ? (await readWaveList(scope)).agents.rows : []
  const { sessionIds, isActive } = sessionsOf(rows, (row) => row.id === handle)
  // A waiting scout has no active row, and one without a scope has none at all
  const isUnfinished = scout.report === null && scout.error === null
  return { subject: scout.concern, markdown: scoutDetail(scout), sessionIds, isActive: isActive || isUnfinished }
}

const DETAIL_LOADERS = { orchestrator: loadOrchestrator, reviewer: loadReviewer, architect: loadArchitect, scout: loadScout }
type DetailRole = keyof typeof DETAIL_LOADERS

/** The notices that tell of an agent's work; none for a scout, which works once without a pause: the fallback read is enough. */
const DETAIL_TOPICS: Record<DetailRole, (id: string) => FactoryTopic[]> = {
  orchestrator: (waveId) => [`wave:${waveId.slice(0, 8)}`],
  reviewer: (waveId) => [`wave:${waveId.slice(0, 8)}`],
  architect: () => ["brainstorm"],
  scout: () => [],
}
const TASK_AGENT_ROLES = ["coder", "documenter"] as const

const isDetailRole = (role: string): role is DetailRole => Object.hasOwn(DETAIL_LOADERS, role)
const isTaskRole = (role: string): boolean => (TASK_AGENT_ROLES as readonly string[]).includes(role)

function SessionView({ sessionId, isActive }: { sessionId: string; isActive: boolean }) {
  const session = useTaskSession(sessionId, isActive)
  return <div className="min-h-0 flex-1"><TaskSession session={session} /></div>
}

const HEADER_BUTTON_CLASS = "shrink-0 rounded-lg px-2 py-1 text-ink-muted hover:bg-surface-elevated hover:text-ink"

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

/** The page's head, then the overview `children` or the session the user chose, then `footer`. */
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
      <LibraryPageHead place={`${role} · ${subject}`} actions={<div className="flex items-center gap-2 text-xs">
        {badge}
        <SessionButtons sessionIds={sessions.sessionIds} shownSessionId={shownSessionId} onShow={setShownSessionId} />
      </div>} />
      {shownSessionId !== null
        ? <SessionView sessionId={shownSessionId} isActive={sessions.isActive} />
        : (
          <div ref={scroller} className="min-h-0 flex-1 overflow-y-auto scrollbar-thin">
            <article className="mx-auto max-w-3xl px-5 py-4 text-sm leading-relaxed text-ink">{children}</article>
          </div>
        )}
      {footer && <footer className="border-t border-divider/50 px-5 py-2 text-xs text-ink-faint">{footer}</footer>}
    </>
  )
}

/** An orchestrator, reviewer, architect or scout; a failed repeated read keeps what is shown. */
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
  // No notice tells that an agent was killed: only the fallback read finds that
  useFactoryNotices(load, { topics: DETAIL_TOPICS[role](id), fallbackMs: detail?.isActive || error !== "" ? RUNNING_FALLBACK_MS : null })
  return (
    <AgentFrame role={role} subject={detail?.subject ?? id.slice(0, 8)} sessions={detail ?? NO_SESSIONS}>
      {error && <ErrorText>{error}</ErrorText>}
      {detail ? <LaTeXMarkdown content={detail.markdown} /> : !error && <p className="text-ink-faint">Loading…</p>}
    </AgentFrame>
  )
}

type OpenedTask = ReturnType<typeof useOpenedTask>

const WAVE_LIST = {
  read: (id: string) => readWaveList({ id }),
  revisionOf: () => null,
  failureText: "Could not load the task's wave",
}

const TEXT_FIELD_SELECTOR = "input, textarea, select, [contenteditable]:not([contenteditable=false])"

function isInTextField(element: EventTarget | null): boolean {
  return element instanceof Element && element.closest(TEXT_FIELD_SELECTOR) !== null
}

/** The brief of the opened task `taskId`; without the task, `listError` says why it cannot be read. */
function Brief({ taskId, opened: { task, detail, error }, listError }: { taskId: string; opened: OpenedTask; listError: string | null }) {
  const timeline = useTaskTimeline(taskId, detail?.sessionId ?? "", task?.running ?? false)
  const loadError = error ?? listError
  if (!task) return loadError ? <ErrorText>{loadError}</ErrorText> : <p className="text-ink-faint">Loading…</p>
  return (
    <>
      {timeline.error && <ErrorText>{timeline.error}</ErrorText>}
      {error && <ErrorText>{error}</ErrorText>}
      <LaTeXMarkdown outline content={taskBrief(task, detail?.lastMessage ?? null, timeline.entries)} />
    </>
  )
}

/** The sessions of a task's coder or documenter. Only a task of a wave has a row in `agents`, any other names its own session. */
function taskSessions({ task, detail }: OpenedTask, agents: readonly AgentRow[]): AgentSessions {
  if (!task) return NO_SESSIONS
  if (task.wave === null) return { sessionIds: detail?.sessionId ? [detail.sessionId] : [], isActive: task.running }
  const isTaskAgent = (row: AgentRow) => row.task === task.id && isTaskRole(row.type)
  return { ...sessionsOf(agents, isTaskAgent), isActive: task.running }
}

/** A coder's or documenter's task. While the focus is in the page, j and k scroll, h and l step through the started tasks of its wave. */
function TaskAgent({ role, taskId, onOpenAgent }: { role: string; taskId: string; onOpenAgent: (handle: string) => void }) {
  const scroller = useRef<HTMLDivElement>(null)
  const opened = useOpenedTask(taskId)
  const { task } = opened
  /** The repo and wave of the task read last, so that the wave's list stays while the next task is read. */
  const [home, setHome] = useState<{ repo: string; waveId: string | null } | null>(null)
  if (task && (home?.repo !== task.repo || home.waveId !== task.wave)) setHome({ repo: task.repo, waveId: task.wave })
  const { error: listError } = useFactoryTasks(home?.repo ?? null)
  const waveId = home?.waveId ?? null
  const { detail: waveList, error: waveError } = useOpenedDetail(waveId, task ? taskRevision(task) : null, WAVE_LIST)
  const sessions = taskSessions(opened, waveList?.agents.rows ?? [])
  const waveTasks = waveList?.waves.find((wave) => wave.id === waveId)?.tasks ?? []
  const waveTask = waveTasks.find((candidate) => candidate.taskId === taskId)
  const siblings = waveTask ? waveTasks.flatMap((candidate) => candidate.taskId ? [{ taskId: candidate.taskId, role: candidate.role }] : []) : []
  const position = siblings.findIndex((sibling) => sibling.taskId === taskId)

  const page = useRef<HTMLDivElement>(null)
  // The page takes the focus so its keys work at once, unless the user is typing, e.g. in the chat beside it
  useEffect(() => {
    if (!isInTextField(document.activeElement)) page.current?.focus({ preventScroll: true })
  }, [taskId])
  const handleKey = (event: KeyboardEvent) => {
    if (event.metaKey || event.ctrlKey || event.altKey || isInTextField(event.target)) return
    const step = { h: -1, l: 1 }[event.key]
    const scroll = { j: -SCROLL_STEP_PX, k: SCROLL_STEP_PX }[event.key]
    if (scroll !== undefined) scroller.current?.scrollBy({ top: scroll })
    const next = step === undefined ? undefined : siblings[position + step]
    if (next) onOpenAgent(`${isTaskRole(next.role) ? next.role : role}:${next.taskId}`)
    if (scroll !== undefined || step !== undefined) event.preventDefault()
  }

  const badge = <>
    {waveTask && <span className="shrink-0 max-w-full break-all font-mono text-ink-muted">{waveTask.key}</span>}
    {siblings.length > 1 && <span className="shrink-0 tabular-nums text-ink-faint">task {position + 1}/{siblings.length}</span>}
  </>
  return (
    <div ref={page} tabIndex={-1} onKeyDown={handleKey} className="flex min-h-0 flex-1 flex-col outline-none">
    <AgentFrame
      key={taskId}
      role={waveTask?.role ?? role}
      subject={task?.title ?? taskId.slice(0, 8)}
      badge={badge}
      sessions={sessions}
      scroller={scroller}
      footer="j k scroll · h l task"
    >
      {waveError && <ErrorText>{waveError}</ErrorText>}
      <Brief taskId={taskId} opened={opened} listError={listError} />
    </AgentFrame>
    </div>
  )
}

function AgentBody({ handle, onOpenAgent }: AgentPageProps) {
  const separator = handle.indexOf(":")
  const role = handle.slice(0, separator)
  const id = handle.slice(separator + 1)
  if (separator > 0 && id && isTaskRole(role)) return <TaskAgent role={role} taskId={id} onOpenAgent={onOpenAgent} />
  if (separator > 0 && id && isDetailRole(role)) return <DetailAgent key={handle} handle={handle} role={role} id={id} />
  return <AgentFrame role="agent" subject={handle} sessions={NO_SESSIONS}><ErrorText>Not an agent handle: {handle}</ErrorText></AgentFrame>
}

interface AgentPageProps {
  handle: string
  /** Show another agent in this place. */
  onOpenAgent: (handle: string) => void
}

/** The agent `handle`. Do not key it by the handle: its wave stays read while the user steps through the tasks. */
export function AgentPage({ handle, onOpenAgent }: AgentPageProps) {
  return <section aria-label="Agent" className="flex h-full min-h-0 flex-col bg-surface"><AgentBody handle={handle} onOpenAgent={onOpenAgent} /></section>
}
