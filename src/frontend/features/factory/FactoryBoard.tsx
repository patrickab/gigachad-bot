// The factory board: a repository's tasks and waves as cards in state columns, with a resizable column gap.
"use client"

import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react"
import { useTabWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { motion } from "framer-motion"
import { Archive, ArchiveRestore, Plus, RotateCcw, Settings, Trash2, X } from "lucide-react"
import { BoardColumn } from "@/components/ui/BoardColumn"
import { ElevatedContainer, ElevationProvider } from "@/components/ui/ElevatedContainer"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { capturePointerDrag } from "@/lib/pointer"
import { StatusDot } from "@/components/ui/StatusDot"
import { InTopBar } from "@/components/ui/top-bar/TopBarSlots"
import { useStoredJson } from "@/hooks/useStoredJson"
import { DEVICE_SETTINGS } from "@/lib/settings/deviceSettings"
import { useLoadWhile } from "@/hooks/useLoadWhile"
import { useNowMs } from "@/hooks/useNowMs"
import { ApiError, callFactory } from "@/lib/client"
import { TASK_STATE_LABELS, type FactoryBoardWave, type FactoryConfig, type FactoryTask, type FactoryTaskRemoval } from "@/lib/domain/factory"
import { baseName } from "@/lib/paths"
import { cn, errorMessage } from "@/lib/utils"
import { FactorySetupDialog } from "./panel/setup/FactorySetupDialog"
import { FactorySetupForm } from "./panel/setup/FactorySetupForm"
import { FactorySettingsDialog } from "./FactorySettingsDialog"
import { NewTaskDialog } from "./NewTaskDialog"
import { BOARD_COLUMNS, WAITING_STATES, shownState, taskStatusLine, taskTone } from "./states"
import { treeOfWaves, waveColumn, waveName, type WaveColumn, type WaveGroup } from "./waveTree"
import { WaveContainers } from "./WaveTree"
import { dismissLaunch, retryLaunch, useFactoryLaunches, useOlderTasks, type FactoryLaunch } from "./useFactoryTasks"
import { ICON_BUTTON_CLASS, PRIMARY_BUTTON_CLASS } from "@/components/ui/controlClasses"
import { formatFlow } from "./usage"

/** Finished tasks shown before "Show all". */
const FINISHED_LIMIT = 10

const CARD_MOTION = {
  initial: { opacity: 0, scale: 0.95 },
  animate: { opacity: 1, scale: 1 },
  exit: { opacity: 0, scale: 0.95 },
  transition: { duration: 0.2 },
}

const MAX_GAP_PX = 64
const DEFAULT_GAP_PX = MAX_GAP_PX
const GAP_KEY_STEP_PX = 8

function parseGap(raw: unknown): number {
  return typeof raw === "number" && Number.isFinite(raw) ? clampGap(raw) : DEFAULT_GAP_PX
}

function clampGap(px: number): number {
  return Math.min(MAX_GAP_PX, Math.max(0, Math.round(px)))
}

/** The gap between two columns, resized by dragging or with the arrow keys, Home and End. `onDrag` gets the gap during a drag, null at its end; `onChange` the one to keep. */
function ColumnGap({ gap, onDrag, onChange }: { gap: number; onDrag: (gap: number | null) => void; onChange: (gap: number) => void }) {
  /** Ends the running drag's listeners and body styles, null while not dragging. */
  const stopDrag = useRef<(() => void) | null>(null)
  // A drag cut short by unmounting must not leave the app unselectable
  useEffect(() => () => stopDrag.current?.(), [])
  const onPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return
    event.preventDefault()
    const startX = event.clientX
    const startGap = gap
    let next = gap
    stopDrag.current = capturePointerDrag(event.currentTarget, event.pointerId, {
      pageCursor: "col-resize",
      onMove: (moved) => {
        next = clampGap(startGap + moved.clientX - startX)
        onDrag(next)
      },
      onEnd: () => {
        stopDrag.current = null
        onChange(next)
        onDrag(null)
      },
    })
  }
  const onKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    const next = { ArrowLeft: gap - GAP_KEY_STEP_PX, ArrowRight: gap + GAP_KEY_STEP_PX, Home: 0, End: MAX_GAP_PX }[event.key]
    if (next === undefined) return
    event.preventDefault()
    onChange(clampGap(next))
  }
  return (
    <div style={{ width: gap }} className="relative shrink-0">
      {/* The hit area stays grabbable at a gap of 0 */}
      <div
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize column gap"
        aria-valuenow={gap}
        aria-valuemin={0}
        aria-valuemax={MAX_GAP_PX}
        tabIndex={0}
        onPointerDown={onPointerDown}
        onKeyDown={onKeyDown}
        className="group/gap absolute inset-y-0 -inset-x-1.5 z-10 flex cursor-col-resize justify-center focus-visible:outline-none"
      >
        <span aria-hidden className="w-px bg-transparent transition-colors group-hover/gap:bg-divider group-focus-visible/gap:bg-ink-muted group-active/gap:bg-divider" />
      </div>
    </div>
  )
}

function newestFirst(left: FactoryTask, right: FactoryTask): number {
  return right.createdAt.localeCompare(left.createdAt)
}

/** `5min`, `3h`, `2d` or `4w`, in the largest unit that fits. */
export function formatAge(createdAt: string, now = Date.now()): string {
  const minutes = Math.max(0, Math.floor((now - Date.parse(createdAt)) / 60_000))
  if (minutes < 60) return `${minutes}min`
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return `${hours}h`
  const days = Math.floor(hours / 24)
  return days < 7 ? `${days}d` : `${Math.floor(days / 7)}w`
}

function parseArchivedIds(raw: unknown): string[] {
  return Array.isArray(raw) ? raw.filter((id): id is string => typeof id === "string") : []
}

function forceWouldAllow(cause: unknown): boolean {
  return cause instanceof ApiError && cause.code === "refused" && cause.detail?.force === true
}

/** One task on the board. Delete asks first, and once more when the factory refuses it for unmerged work. */
function TaskCard({ task, archived, waveLabel, onArchive, onOpen, onDelete, onDeleteError }: {
  task: FactoryTask
  /** Whether the task is archived, null when it cannot be (not finished). */
  archived: boolean | null
  waveLabel?: string | null
  onArchive: () => void
  onOpen: () => void
  /** Drops unmerged work only with `force`; throws the factory's refusal. */
  onDelete: (force: boolean) => Promise<unknown>
  onDeleteError: (message: string) => void
}) {
  const [confirming, setConfirming] = useState(false)
  const [deleting, setDeleting] = useState(false)
  /** Why the factory refused a delete that `force` would allow. */
  const [refusal, setRefusal] = useState<string | null>(null)
  const now = useNowMs()
  const state = shownState(task)
  const failed = state === "blocked" || state === "interrupted"
  // The backend refuses to delete a merged task of a wave
  const revertsCode = task.state === "done" && Boolean(task.merged) && task.wave == null
  const close = () => {
    setConfirming(false)
    setRefusal(null)
  }
  const remove = async (force: boolean) => {
    setDeleting(true)
    onDeleteError("")
    try {
      await onDelete(force)
      close()
    } catch (cause) {
      if (!force && forceWouldAllow(cause)) setRefusal(errorMessage(cause, "Could not delete the task"))
      else {
        onDeleteError(errorMessage(cause, "Could not delete the task"))
        close()
      }
    } finally {
      setDeleting(false)
    }
  }
  return (
    <ElevatedContainer hoverLift className="group relative rounded-xl border border-divider/40 shadow-[var(--shadow-md)]">
      <button
        type="button"
        onClick={onOpen}
        className="flex w-full flex-col gap-2 rounded-xl p-4 text-left"
      >
        <span className="break-words pr-6 text-sm font-semibold text-ink">{task.title}</span>
        <span className="flex min-w-0 items-center gap-2 text-[11px]">
          <StatusDot tone={taskTone(task)} />
          <span className={cn("min-w-0 flex-1 truncate", failed ? "text-danger" : "text-ink-subtle")}>{taskStatusLine(task)}</span>
          <span aria-label="Age" className="shrink-0 tabular-nums text-ink-faint">{formatAge(task.createdAt, now)}</span>
        </span>
        {state === "blocked" && task.reason && <span className="truncate text-[11px] text-ink-subtle">{task.reason}</span>}
        {state === "waiting_answer" && task.question && <span aria-label="Question" className="line-clamp-3 whitespace-pre-wrap text-[11px] text-ink-muted">{task.question}</span>}
        {refusal !== null && <span className="line-clamp-3 text-[11px] text-ink-subtle">{refusal}</span>}
        {waveLabel && <span aria-label="Wave" className="truncate text-[11px] text-ink-faint">{waveLabel}</span>}
        {/* The delete question covers this row, so asking never resizes the card. */}
        <span className={cn("flex h-6 min-w-0 items-center gap-1 text-[11px] text-ink-faint", confirming && "invisible")}>
          {task.usage && (
            <span aria-label="Tokens and cost" className="ml-auto shrink-0 tabular-nums">
              {formatFlow(task.usage)}
            </span>
          )}
        </span>
      </button>
      {!confirming && (
        <div className="absolute right-2 top-2 flex opacity-0 focus-within:opacity-100 group-hover:opacity-100">
          {archived !== null && (
            <IconButton
              icon={archived ? ArchiveRestore : Archive}
              label={`${archived ? "Unarchive" : "Archive"} ${task.title}`}
              onClick={onArchive}
            />
          )}
          {task.actions.includes("tasks.remove") && (
            <IconButton icon={Trash2} label={`Delete ${task.title}`} onClick={() => setConfirming(true)} />
          )}
        </div>
      )}
      {confirming && (
        <div className="absolute inset-x-4 bottom-4 grid h-6 items-center">
          {refusal === null
            ? <InlineConfirm question={revertsCode ? "Delete and revert its code?" : "Delete this task?"} busy={deleting} onYes={() => void remove(false)} onNo={close} />
            : <InlineConfirm question="Delete anyway?" busy={deleting} onYes={() => void remove(true)} onNo={close} />}
        </div>
      )}
    </ElevatedContainer>
  )
}

/** A task start on its way, or refused with its reason. */
function LaunchCard({ launch }: { launch: FactoryLaunch }) {
  const { repo, title } = launch.body
  const failed = launch.error !== null
  return (
    <ElevatedContainer className="relative rounded-xl border border-divider/40 shadow-[var(--shadow-md)]">
      <div role="group" aria-label={title} className="flex w-full flex-col gap-2 rounded-xl p-4">
        <span className="break-words pr-14 text-sm font-semibold text-ink">{title}</span>
        <span role="status" className="flex min-w-0 items-center gap-2 text-[11px]">
          <StatusDot tone={failed ? "error" : "active"} />
          <span className={cn("truncate", failed ? "text-danger" : "text-ink-subtle")}>{failed ? "Could not start" : TASK_STATE_LABELS.starting}</span>
        </span>
        {failed && <span className="line-clamp-3 text-[11px] text-ink-subtle">{launch.error}</span>}
      </div>
      {failed && (
        <div className="absolute right-2 top-2 flex">
          <IconButton icon={RotateCcw} label={`Retry ${title}`} onClick={() => void retryLaunch(repo, launch.id)} />
          <IconButton icon={X} label={`Dismiss ${title}`} onClick={() => dismissLaunch(repo, launch.id)} />
        </div>
      )}
    </ElevatedContainer>
  )
}

/** The board of the repo at path `repo`. `tasks` lacks the older finished ones: "Show all" reads them. */
export function FactoryBoard({ repo, tasks: currentTasks, waves, error, refresh, onOpenTask, onOpenSession }: {
  repo: string
  tasks: FactoryTask[]
  waves: FactoryBoardWave[]
  error: string | null
  refresh: () => Promise<void>
  onOpenTask: (taskId: string) => void
  onOpenSession: (sessionId: string) => void
}) {
  useTabWorkingDirectory(repo)
  const [newTaskOpen, setNewTaskOpen] = useState(false)
  const launches = useFactoryLaunches(repo)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [isSetupOpen, setSetupOpen] = useState(false)
  const [config, setConfig] = useState<FactoryConfig | null>(null)
  const loadConfig = useCallback(() => callFactory<FactoryConfig>("config.get", { repo }), [repo])
  useLoadWhile(true, loadConfig, setConfig)
  const missingConfig = config !== null && !config.exists
  const [showAllFinished, setShowAllFinished] = useState(false)
  const { olderTasks, isLoading: isLoadingOlder, error: olderError, refresh: refreshOlder } = useOlderTasks(repo, currentTasks, showAllFinished)
  const tasks = useMemo(() => [...currentTasks, ...olderTasks], [currentTasks, olderTasks])
  const [showArchived, setShowArchived] = useState(false)
  const [archivedIds, updateArchived] = useStoredJson(`gigachad:factory-archived:${repo}`, parseArchivedIds)
  const toggleArchived = (id: string) => updateArchived((ids) => (ids.includes(id) ? ids.filter((other) => other !== id) : [...ids, id]))
  const [deleteError, setDeleteError] = useState("")
  const deleteTask = async (id: string, force: boolean) => {
    await callFactory<FactoryTaskRemoval>("tasks.remove", force ? { id, force } : { id })
    await Promise.all([refresh(), refreshOlder()])
  }
  const listed = useMemo(() => new Map(waves.map((wave) => [wave.id, wave])), [waves])
  // `== null`: a task of an older factory has no `wave`
  const waveOf = useCallback((task: FactoryTask) => (task.wave == null ? undefined : listed.get(task.wave)), [listed])
  const labelOf = (task: FactoryTask) => {
    const wave = waveOf(task)
    return wave ? waveName(wave) : null
  }
  // A listed wave's done tasks collect in its container, every other task is a card of its own
  const { doneTasks, columnsTasks } = useMemo(() => {
    const done = new Map<string, FactoryTask[]>()
    const rest: FactoryTask[] = []
    for (const task of [...tasks].sort(newestFirst)) {
      const wave = waveOf(task)
      if (wave && shownState(task) === "done") done.set(wave.id, [...(done.get(wave.id) ?? []), task])
      else rest.push(task)
    }
    return { doneTasks: done, columnsTasks: rest }
  }, [tasks, waveOf])
  const waveTrees = useMemo(() => {
    const byColumn = new Map<WaveColumn, FactoryBoardWave[]>()
    for (const wave of waves) {
      const column = waveColumn(wave, wave.counts.done > 0 || doneTasks.has(wave.id))
      if (column) byColumn.set(column, [...(byColumn.get(column) ?? []), wave])
    }
    return new Map([...byColumn].map(([column, inColumn]) => [column, { tree: treeOfWaves(inColumn), count: inColumn.length }]))
  }, [waves, doneTasks])
  const renderWaveTask = (task: FactoryTask) => (
    <TaskCard
      task={task}
      archived={null}
      onArchive={() => {}}
      onOpen={() => onOpenTask(task.id)}
      onDelete={(force) => deleteTask(task.id, force)}
      onDeleteError={setDeleteError}
    />
  )
  const [storedGap, updateGap] = useStoredJson(DEVICE_SETTINGS.factoryColumnGap.key, parseGap)
  /** The gap while a drag moves it, null otherwise. */
  const [dragGap, setDragGap] = useState<number | null>(null)
  const gap = dragGap ?? storedGap
  const changeGap = (next: number) => updateGap(() => next)
  const renderLaunches = (oldestFirst: FactoryLaunch[]) => [...oldestFirst].reverse().map((launch) => (
    <motion.div key={launch.id} layout {...CARD_MOTION}>
      <LaunchCard launch={launch} />
    </motion.div>
  ))
  const renderWaves = (key: string, group: WaveGroup | undefined, defaultOpen: boolean) => group && (
    <motion.div key={key} layout className="flex min-w-0 flex-col gap-2.5">
      <WaveContainers group={group} doneTasks={doneTasks} renderTask={renderWaveTask} onOpenSession={onOpenSession} defaultOpen={defaultOpen} />
    </motion.div>
  )
  const renderTasks = (list: FactoryTask[], isFinished: boolean) => list.map((task) => (
    <motion.div key={task.id} layout layoutId={task.id} {...CARD_MOTION}>
      <TaskCard
        task={task}
        archived={isFinished ? archivedIds.includes(task.id) : null}
        waveLabel={labelOf(task)}
        onArchive={() => toggleArchived(task.id)}
        onOpen={() => onOpenTask(task.id)}
        onDelete={(force) => deleteTask(task.id, force)}
        onDeleteError={setDeleteError}
      />
    </motion.div>
  ))

  return (
    // Lanes start at --surface, the level of the sidebar beside them
    <ElevationProvider base={1}>
      <div className="flex h-full flex-col">
        <InTopBar name="title">
          {/* Larger than a top-bar control, and set lower: the title of the page */}
          <h2 className="truncate pl-5 pt-3 text-xl font-semibold tracking-tight text-ink select-none">Factory <span className="font-normal text-ink-muted">· {baseName(repo)}</span></h2>
        </InTopBar>
        <InTopBar name="center">
          <div className="flex items-center gap-2">
            <button type="button" aria-label="Factory settings" onClick={() => setSettingsOpen(true)} className={ICON_BUTTON_CLASS}>
              <Settings className="h-4 w-4" />
            </button>
            <button type="button" disabled={missingConfig} onClick={() => setNewTaskOpen(true)} className={cn(PRIMARY_BUTTON_CLASS, "flex items-center gap-1.5")}>
              <Plus className="h-3.5 w-3.5" />
              New task
            </button>
          </div>
        </InTopBar>
        <ErrorText className="px-8 pt-3">{error ?? olderError ?? deleteError}</ErrorText>
        {missingConfig && (
          <div className="mx-auto flex min-h-0 w-full max-w-3xl flex-1 flex-col py-6 [&_input]:bg-surface/60 [&_textarea]:bg-surface/60">
            <FactorySetupForm repo={repo} onSaved={() => setConfig({ exists: true })} />
          </div>
        )}
        <div className={cn("min-h-0 flex-1 overflow-x-auto px-16 pb-10 pt-6 scrollbar-thin", missingConfig ? "hidden" : "flex")}>
          {BOARD_COLUMNS.map((column, index) => {
            const inColumn = columnsTasks.filter((task) => column.states.includes(shownState(task)))
            const isFinished = column.id === "finished"
            const isWorking = column.id === "working"
            const archivedCount = isFinished ? inColumn.filter((task) => archivedIds.includes(task.id)).length : 0
            const showWaves = !(isFinished && showArchived && archivedCount > 0)
            const columnWaves = showWaves ? waveTrees.get(column.id as WaveColumn) : undefined
            const waitingTasks = isWorking ? inColumn.filter((task) => WAITING_STATES.includes(shownState(task))) : []
            const waitingLaunches = isWorking ? launches.filter((launch) => launch.error !== null) : []
            const waitingWaves = isWorking ? waveTrees.get("waiting") : undefined
            const waitingCount = waitingTasks.length + waitingLaunches.length + (waitingWaves?.count ?? 0)
            // Finished shows what waits for inspection, or the archive while that is opened.
            const columnTasks = isFinished
              ? inColumn.filter((task) => archivedIds.includes(task.id) === !showWaves)
              : inColumn.filter((task) => !waitingTasks.includes(task))
            const columnLaunches = isWorking ? launches.filter((launch) => launch.error === null) : []
            const waveCount = waveTrees.get(column.id as WaveColumn)?.count ?? 0
            const count = waveCount + (isFinished ? inColumn.length - archivedCount : columnTasks.length + columnLaunches.length)
            const capped = isFinished && !showAllFinished && columnTasks.length > FINISHED_LIMIT
            const shown = capped ? columnTasks.slice(0, FINISHED_LIMIT) : columnTasks
            return (
              <Fragment key={column.id}>
                {index > 0 && <ColumnGap gap={gap} onDrag={setDragGap} onChange={changeGap} />}
                <BoardColumn
                  role="region"
                  aria-label={column.title}
                  title={column.title}
                  titleAs="h3"
                  count={count}
                  countExtra={archivedCount > 0 && (
                    <>
                      {count > 0 && <span aria-hidden className="text-[11px] text-ink-faint">|</span>}
                      <button
                        type="button"
                        aria-label="Archived"
                        aria-pressed={showArchived}
                        onClick={() => setShowArchived((open) => !open)}
                        className={cn(
                          "rounded text-[11px] tabular-nums hover:text-ink",
                          showArchived ? "text-ink" : "text-ink-faint",
                        )}
                      >
                        {archivedCount}
                      </button>
                    </>
                  )}
                  marker={<StatusDot tone={count === 0 ? "idle" : column.tone} />}
                  className="min-w-[15rem] border-divider/30"
                  bodyProps={{ className: "flex min-h-0 flex-1 flex-col gap-2.5" }}
                  footer={<>
                    {isFinished && isLoadingOlder && <span role="status" className="px-1 py-1 text-[11px] text-ink-faint">Loading older tasks…</span>}
                    {isFinished && !showAllFinished && (
                      <button
                        type="button"
                        onClick={() => setShowAllFinished(true)}
                        className="rounded px-1 py-1 text-left text-[11px] text-ink-subtle hover:text-ink"
                      >
                        Show all{capped && ` ${columnTasks.length}`}
                      </button>
                    )}
                  </>}
                >
                  {waitingCount > 0 && (
                    <motion.section key="waiting" layout aria-label="Waiting" className="flex min-w-0 flex-col gap-2.5 border-b border-divider/30 pb-3">
                      <h4 className="flex items-baseline gap-2 text-[11px] font-medium text-warning select-none">
                        Waiting <span className="tabular-nums">{waitingCount}</span>
                      </h4>
                      {renderLaunches(waitingLaunches)}
                      {renderWaves("waiting-waves", waitingWaves?.tree, true)}
                      {renderTasks(waitingTasks, false)}
                    </motion.section>
                  )}
                  {renderLaunches(columnLaunches)}
                  {renderWaves("waves", columnWaves?.tree, !isFinished)}
                  {renderTasks(shown, isFinished)}
                </BoardColumn>
              </Fragment>
            )
          })}
        </div>
      </div>
      <NewTaskDialog repo={repo} open={newTaskOpen} onClose={() => setNewTaskOpen(false)} />
      <FactorySettingsDialog repo={repo} open={settingsOpen} onClose={() => setSettingsOpen(false)} onEditConfig={() => { setSettingsOpen(false); setSetupOpen(true) }} />
      <FactorySetupDialog repo={repo} open={isSetupOpen} onClose={() => setSetupOpen(false)} onSaved={() => { setSetupOpen(false); setConfig({ exists: true }) }} />
    </ElevationProvider>
  )
}
