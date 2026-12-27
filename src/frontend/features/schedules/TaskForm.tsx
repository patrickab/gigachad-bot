// One scheduled task as a page to edit: when it runs, where, and what the agent is told. Save shows once something changed.
// - Unsaved edits outlive the page: opening another task drops nothing
// - A task changed elsewhere, e.g. by an agent, is taken over; over unsaved edits the form asks which of the two to keep
// - A time is one of the schedule's timezone: this browser's for a new task, named where the task's differs
"use client"

import { useEffect, useMemo, type ComponentProps, type FormEvent, type ReactNode } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { EDITOR_INPUT_CLASS, EDITOR_TITLE_CLASS, EditorPage, EditorProperty } from "@/components/ui/EditorPage"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { usePreviewModels } from "@/hooks/usePreviewModels"
import { useStore } from "@/hooks/useStore"
import { piSessionRepository, usePiRepositories } from "@/features/threads/sessionCheckouts"
import { useHarnessCatalog } from "@/features/threads/threadLists"
import { useSessionRows } from "@/features/threads/threadSessions"
import { createScheduledTask, replaceScheduledTask, type ModelRef } from "@/lib/client"
import { browserTimezone, draftOf, MONTH_DAYS, newScheduleDraft, scheduleOf, type Frequency, type ScheduleDraft, type ScheduledTask, type TaskDefinition } from "@/lib/domain/schedules"
import { INHERITED_MODEL, modelRefFor, PI_HARNESS, selectableHarnesses } from "@/lib/domain/threads"
import { baseName } from "@/lib/paths"
import { createStore } from "@/lib/store"

const SELECT_CLASS = "max-w-full truncate text-left text-xs text-ink"

const FREQUENCIES: { value: Frequency; label: string }[] = [
  { value: "once", label: "Once" },
  { value: "interval", label: "At an interval" },
  { value: "daily", label: "Every day" },
  { value: "weekdays", label: "Weekdays" },
  { value: "weekly", label: "Every week" },
  { value: "biweekly", label: "Biweekly" },
  { value: "monthly", label: "Monthly" },
  { value: "cron", label: "Cron" },
]
const UNITS = [{ value: "minutes", label: "Minutes" }, { value: "hours", label: "Hours" }, { value: "days", label: "Days" }]
const WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"].map((label, day) => ({ value: String(day), label }))
const MONTH_DAY_OPTIONS = MONTH_DAYS.map((day) => ({ value: day, label: day }))
const NEW_SESSIONS = "new"
/** Sessions offered to continue, the newest ones. */
const SESSIONS_OFFERED = 40
const DEFAULT_MODEL = ""
const NO_FOLDER = ""

const modelKey = (model: ModelRef) => `${model.harness} ${model.model}`

interface Fields {
  title: string
  prompt: string
  draft: ScheduleDraft
  /** The session it continues, or `NEW_SESSIONS`. */
  target: string
  /** Never preselected: the lists reload while the form is open, and a run works unattended in this folder. */
  folder: string
  model: ModelRef | null
}

/** Edits begun on `base`, when the stored task read `seen`; `sent` is what the last save made of it. */
interface Edits { fields: Fields; base: Fields; seen: string; sent?: string; isSaving?: boolean }

/** The edits by task id. Outside the form: a save may answer after its page was left, or opened again. */
const editsById = createStore<ReadonlyMap<string, Edits>>(new Map())

function setEdits(key: string, edits: Edits | undefined) {
  const next = new Map(editsById.get())
  if (edits) next.set(key, edits)
  else next.delete(key)
  editsById.set(next)
}

/** Forget the edits of a task, e.g. once it is deleted. */
export const dropEdits = (taskId: string): void => setEdits(taskId, undefined)

function fieldsOf(task: ScheduledTask | undefined): Fields {
  return {
    title: task?.title ?? "", prompt: task?.prompt ?? "", target: task?.threadId ?? NEW_SESSIONS, folder: task?.cwd ?? NO_FOLDER,
    draft: task ? draftOf(task.schedule, Date.now()) : newScheduleDraft(Date.now()),
    model: task?.model ? { ...task.model, thinking: task.model.thinking ?? null } : null,
  }
}

/** What the form edits of a stored task, to tell whether it changed. */
const contentOf = (task: ScheduledTask | undefined) =>
  JSON.stringify(task ? [task.title, task.prompt, task.schedule, task.threadId, task.cwd, task.model] : null)

const isSame = (one: Fields, other: Fields) => JSON.stringify(one) === JSON.stringify(other)

const isEditedOf = ({ fields, base }: Edits) => !isSame(fields, base)

/** The edits of `task`'s form, and what becomes of them when the stored task changes. */
function useEdits(task: ScheduledTask | undefined) {
  const key = task?.id ?? NEW_SESSIONS
  const stored = contentOf(task)
  const untouched = useMemo<Edits>(() => {
    const fields = fieldsOf(task)
    return { fields, base: fields, seen: stored }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- each poll brings a new object of the same task, `stored` tells a change
  }, [stored])
  // Saved ones hold until the stored task moves on: the list is read again only a while after the save
  const currentOf = (kept: Edits | undefined) => kept && (isEditedOf(kept) || kept.seen === stored) ? kept : untouched
  const kept = useStore(editsById, (all) => all.get(key))
  // The save has arrived: from here on any other stored content is somebody else's change, also the one from before the save
  useEffect(() => {
    if (!kept || kept.isSaving || kept.sent !== stored) return
    setEdits(key, isEditedOf(kept) ? { ...kept, seen: stored, sent: undefined } : undefined)
  }, [key, kept, stored])
  const edits = currentOf(kept)
  const { fields, seen, sent, isSaving = false } = edits
  const isEdited = isEditedOf(edits)
  return {
    fields, isEdited, isSaving, isOutdated: isEdited && !isSaving && stored !== seen && stored !== sent,
    takeStored: () => dropEdits(key),
    change: (part: Partial<Fields>) => {
      const current = currentOf(editsById.get().get(key))
      setEdits(key, { ...current, fields: { ...current.fields, ...part } })
    },
    startSaving: () => setEdits(key, { ...edits, isSaving: true }),
    /** The save of `saved` ended with `result`, null when it was refused. What was typed since stays an edit. */
    settle: (saved: Fields, result: ScheduledTask | null) => {
      const current = editsById.get().get(key)
      // Deleted meanwhile
      if (!current) return
      if (!result) return setEdits(key, { ...current, isSaving: false })
      // The next new task starts blank
      if (key === NEW_SESSIONS && isSame(current.fields, saved)) return dropEdits(key)
      setEdits(key, { ...current, base: saved, sent: contentOf(result), isSaving: false })
    },
  }
}

export function TaskForm({ task, onSave, state, notice, children }: {
  task?: ScheduledTask
  /** The stored task, null when it was refused. */
  onSave: (save: () => Promise<ScheduledTask>) => Promise<ScheduledTask | null>
  /** A property above the others. */
  state?: ReactNode
  notice?: ReactNode
  /** Below the prompt. */
  children?: ReactNode
}) {
  const { fields, isEdited, isSaving, isOutdated, takeStored, change, startSaving, settle } = useEdits(task)
  const { title, prompt, draft, target, folder, model } = fields

  const repositories = usePiRepositories()
  const { rows } = useSessionRows()
  const { harnesses } = useHarnessCatalog()
  const preview = usePreviewModels()

  const recentFolders = rows.flatMap((row) => piSessionRepository(row, repositories)?.path ?? [])
  const folders = [...new Set([...(task?.cwd ? [task.cwd] : []), ...recentFolders, ...repositories.map((repository) => repository.path)])]
  const folderOptions = [...(folder ? [] : [{ value: NO_FOLDER, label: "Choose a folder" }]), ...folders.map((path) => ({ value: path, label: baseName(path) }))]

  const threads = rows.flatMap((row) => row.thread ?? [])
  const offered = threads.filter((thread, index) => !thread.archived && index < SESSIONS_OFFERED || thread.threadId === target)
  const targets = [{ value: NEW_SESSIONS, label: "New session" }, ...offered.map((thread) => ({ value: thread.threadId, label: thread.title || "Untitled session" }))]
  if (!targets.some((option) => option.value === target)) targets.push({ value: target, label: "Session no longer listed" })

  const models = selectableHarnesses(harnesses).flatMap((harness) =>
    harness.models.filter((offer) => offer.id !== INHERITED_MODEL).map((offer) => ({ ref: modelRefFor(harness, offer, null), label: offer.label })))
  // What runs, which in a preview may differ from the saved model
  const shown = model?.harness === PI_HARNESS ? { ...model, model: preview.runs(model.model) } : model
  if (shown && !models.some((offer) => modelKey(offer.ref) === modelKey(shown))) models.push({ ref: shown, label: shown.model })
  const pickModel = (key: string) => {
    const picked = models.find((offer) => modelKey(offer.ref) === key)?.ref ?? null
    // Set at once: the task may be saved before the preview has answered
    change({ model: picked })
    if (picked?.harness === PI_HARNESS) preview.pick(picked.model, () => {})
  }

  const schedule = scheduleOf(draft)
  const isNewSessions = target === NEW_SESSIONS
  const isComplete = Boolean(title.trim() && prompt.trim() && schedule && (!isNewSessions || folder))

  const definition: TaskDefinition | null = schedule && { title, prompt, schedule, ...(isNewSessions ? { cwd: folder, model } : { threadId: target }) }
  const isChanged = !task || isEdited

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    if (!isComplete || !definition || !isChanged || isSaving) return
    startSaving()
    const stored = await onSave(() => task ? replaceScheduledTask(task.id, definition) : createScheduledTask(definition))
    settle(fields, stored)
  }

  return (
    <form onSubmit={submit} aria-label={task ? "Scheduled task" : "New scheduled task"} className="flex min-h-0 flex-1 flex-col">
      <EditorPage
        notice={<>
          {isOutdated && <p role="status" className="mt-auto shrink-0 border-t border-divider/50 px-4 py-2 text-xs text-ink-muted">
            This task was changed elsewhere while you edited it. Save replaces that change.{" "}
            <button type="button" onClick={takeStored} className="rounded text-ink underline-offset-2 hover:underline">Discard my edits</button>
          </p>}
          {notice}
        </>}
        actions={isChanged && <button type="submit" disabled={!isComplete || isSaving}
          className="shrink-0 rounded-md px-2 py-1 text-xs text-ink transition-colors hover:bg-hover disabled:opacity-40">
          {task ? "Save" : "Create"}
        </button>}
        title={<input autoFocus={!task} aria-label="Title" placeholder="Title" maxLength={200} value={title} onChange={(event) => change({ title: event.target.value })} className={EDITOR_TITLE_CLASS} />}
        properties={<>
          {state}
          <ScheduleFields draft={draft} onChange={(part) => change({ draft: { ...draft, ...part } })} />
          <EditorProperty label="Session"><Select ariaLabel="Session" options={targets} value={target} onChange={(next) => change({ target: next })} /></EditorProperty>
          {isNewSessions && <>
            <EditorProperty label="Folder"><Select ariaLabel="Folder" options={folderOptions} value={folder} onChange={(next) => change({ folder: next })} /></EditorProperty>
            <EditorProperty label="Model">
              <Select ariaLabel="Model" value={shown ? modelKey(shown) : DEFAULT_MODEL}
                options={[{ value: DEFAULT_MODEL, label: "Default" }, ...models.map((offer) => ({ value: modelKey(offer.ref), label: offer.label }))]}
                onChange={pickModel} />
            </EditorProperty>
          </>}
        </>}>
        <PromptField prompt={prompt} onChange={(next) => change({ prompt: next })} />
        {children}
      </EditorPage>
    </form>
  )
}

const Select = (props: Omit<ComponentProps<typeof StyledSelect>, "variant" | "className">) => <StyledSelect variant="inline" className={SELECT_CLASS} {...props} />

/** The prompt as editable markdown, as tall as its text and at least what the page leaves. */
function PromptField({ prompt, onChange }: { prompt: string; onChange: (prompt: string) => void }) {
  return (
    // The markdown's own buttons (copying a table) must not submit the form
    <div role="group" aria-label="Prompt" className="relative mt-4 flex min-h-60 flex-1 shrink-0 cursor-text flex-col"
      onClick={(event) => { if ((event.target as Element).closest("button")) event.preventDefault() }}>
      {!prompt && <span aria-hidden className="pointer-events-none absolute left-0 top-0 text-sm text-ink-faint">What should the agent do?</span>}
      <LaTeXMarkdown content={prompt} onContentChange={onChange} savesWhileTyping padding={0} style={{ flex: "1 0 auto" }} />
    </div>
  )
}

function ScheduleFields({ draft, onChange }: { draft: ScheduleDraft; onChange: (part: Partial<ScheduleDraft>) => void }) {
  const { frequency } = draft
  const hasDay = frequency === "weekly" || frequency === "biweekly"
  const hasTime = frequency === "daily" || frequency === "weekdays" || frequency === "monthly" || hasDay
  const zone = draft.timezone === browserTimezone() ? "" : ` (${draft.timezone})`
  return (
    <>
      <EditorProperty label="Repeat">
        <Select ariaLabel="Repeat" options={FREQUENCIES} value={frequency} onChange={(value) => onChange({ frequency: value as Frequency })} />
      </EditorProperty>
      {frequency === "once" && <EditorProperty label={`Time${zone}`}>
        <input type="datetime-local" aria-label="Time" value={draft.runAt} onChange={(event) => onChange({ runAt: event.target.value })} className={EDITOR_INPUT_CLASS} />
      </EditorProperty>}
      {frequency === "interval" && <>
        <EditorProperty label="Every">
          <input type="number" min={1} aria-label="Every" value={draft.every} onChange={(event) => onChange({ every: event.target.value })} className={EDITOR_INPUT_CLASS} />
        </EditorProperty>
        <EditorProperty label="Unit">
          <Select ariaLabel="Unit" options={UNITS} value={draft.unit} onChange={(value) => onChange({ unit: value as ScheduleDraft["unit"] })} />
        </EditorProperty>
      </>}
      {hasDay && <EditorProperty label="Day">
        <Select ariaLabel="Day" options={WEEKDAYS} value={draft.weekday} onChange={(weekday) => onChange({ weekday })} />
      </EditorProperty>}
      {frequency === "monthly" && <EditorProperty label="Day of the month">
        <Select ariaLabel="Day of the month" options={MONTH_DAY_OPTIONS} value={draft.monthDay} onChange={(monthDay) => onChange({ monthDay })} />
      </EditorProperty>}
      {hasTime && <EditorProperty label={`Time${zone}`}>
        <input type="time" aria-label="Time" value={draft.time} onChange={(event) => onChange({ time: event.target.value })} className={EDITOR_INPUT_CLASS} />
      </EditorProperty>}
      {frequency === "cron" && <EditorProperty label={`Expression${zone}`}>
        <input aria-label="Expression" value={draft.cron} onChange={(event) => onChange({ cron: event.target.value })} className={`${EDITOR_INPUT_CLASS} font-mono`} />
      </EditorProperty>}
    </>
  )
}
