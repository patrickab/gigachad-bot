// The form of one scheduled task: when it runs, where, and what the agent is told.
// - A time is one of the schedule's timezone: this browser's for a new task, named where the task's differs
"use client"

import { useState, type FormEvent } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { Field } from "@/components/ui/Field"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { usePreviewModels } from "@/hooks/usePreviewModels"
import { piSessionRepository, usePiRepositories } from "@/features/threads/sessionCheckouts"
import { useHarnessCatalog } from "@/features/threads/threadLists"
import { useSessionRows } from "@/features/threads/threadSessions"
import { createScheduledTask, replaceScheduledTask, type ModelRef } from "@/lib/client"
import { browserTimezone, draftOf, MONTH_DAYS, newScheduleDraft, scheduleOf, type Frequency, type ScheduleDraft, type ScheduledTask, type TaskDefinition } from "@/lib/domain/schedules"
import { INHERITED_MODEL, modelRefFor, PI_HARNESS, selectableHarnesses } from "@/lib/domain/threads"
import { baseName } from "@/lib/paths"

const INPUT_CLASS = "h-[2.125rem] w-full min-w-0 rounded-lg border border-divider px-2.5 py-2 text-xs text-ink outline-none shadow-[var(--inner-highlight)] focus:border-divider-strong dark:[color-scheme:dark]"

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
const PROMPT_PADDING_PX = 24

const modelKey = (model: ModelRef) => `${model.harness} ${model.model}`

export function TaskForm({ task, onSave }: { task?: ScheduledTask; onSave: (save: () => Promise<unknown>) => Promise<void> }) {
  const [title, setTitle] = useState(task?.title ?? "")
  const [prompt, setPrompt] = useState(task?.prompt ?? "")
  const [draft, setDraft] = useState(() => task ? draftOf(task.schedule, Date.now()) : newScheduleDraft(Date.now()))
  const [target, setTarget] = useState(task?.threadId ?? NEW_SESSIONS)
  // Never preselected: the lists reload while the form is open, and a run works unattended in this folder
  const [folder, setFolder] = useState(task?.cwd ?? NO_FOLDER)
  const [model, setModel] = useState<ModelRef | null>(task?.model ? { ...task.model, thinking: task.model.thinking ?? null } : null)
  const [isSaving, setIsSaving] = useState(false)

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
    setModel(picked)
    if (picked?.harness === PI_HARNESS) preview.pick(picked.model, () => {})
  }

  const schedule = scheduleOf(draft)
  const isNewSessions = target === NEW_SESSIONS
  const isComplete = Boolean(title.trim() && prompt.trim() && schedule && (!isNewSessions || folder))

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    if (!isComplete || !schedule || isSaving) return
    const definition: TaskDefinition = { title, prompt, schedule, ...(isNewSessions ? { cwd: folder, model } : { threadId: target }) }
    setIsSaving(true)
    await onSave(() => task ? replaceScheduledTask(task.id, definition) : createScheduledTask(definition))
    setIsSaving(false)
  }

  return (
    <form onSubmit={submit} aria-label={task ? "Scheduled task" : "New scheduled task"} className="flex flex-1 flex-col gap-4">
      <Field label="Title">
        <input autoFocus={!task} aria-label="Title" maxLength={200} value={title} onChange={(event) => setTitle(event.target.value)} className={INPUT_CLASS} />
      </Field>
      <ScheduleFields draft={draft} onChange={(part) => setDraft((current) => ({ ...current, ...part }))} />
      <div className="grid grid-cols-3 gap-3">
        <Field label="Session"><StyledSelect ariaLabel="Session" options={targets} value={target} onChange={setTarget} /></Field>
        {isNewSessions && <>
          <Field label="Folder">
            <StyledSelect ariaLabel="Folder" options={folderOptions} value={folder} onChange={setFolder} />
          </Field>
          <Field label="Model">
            <StyledSelect ariaLabel="Model" value={shown ? modelKey(shown) : DEFAULT_MODEL}
              options={[{ value: DEFAULT_MODEL, label: "Default" }, ...models.map((offer) => ({ value: modelKey(offer.ref), label: offer.label }))]}
              onChange={pickModel} />
          </Field>
        </>}
      </div>
      <PromptField prompt={prompt} onChange={setPrompt} />
      <button type="submit" disabled={!isComplete || isSaving}
        className="self-end rounded-md bg-surface-elevated px-3 py-1.5 text-xs text-ink transition-colors hover:bg-hover disabled:opacity-40">
        {task ? "Save" : "Create"}
      </button>
    </form>
  )
}

/** The prompt as editable markdown, as tall as the window leaves room for. */
function PromptField({ prompt, onChange }: { prompt: string; onChange: (prompt: string) => void }) {
  return (
    <div role="group" aria-label="Prompt" className="flex flex-1 flex-col gap-1">
      <span className="text-[11px] text-ink-subtle">Prompt</span>
      <div className="relative min-h-60 flex-1 overflow-hidden rounded-lg bg-surface">
        {/* The markdown's own buttons (copying a table) must not submit the form */}
        <div className="absolute inset-0 flex cursor-text flex-col overflow-y-auto"
          onClick={(event) => { if ((event.target as Element).closest("button")) event.preventDefault() }}>
          <LaTeXMarkdown content={prompt} onContentChange={onChange} savesWhileTyping padding={PROMPT_PADDING_PX} style={{ flex: "1 0 auto" }} />
        </div>
      </div>
    </div>
  )
}

function ScheduleFields({ draft, onChange }: { draft: ScheduleDraft; onChange: (part: Partial<ScheduleDraft>) => void }) {
  const { frequency } = draft
  const hasDay = frequency === "weekly" || frequency === "biweekly"
  const hasTime = frequency === "daily" || frequency === "weekdays" || frequency === "monthly" || hasDay
  const zone = draft.timezone === browserTimezone() ? "" : ` (${draft.timezone})`
  return (
    <div className="grid grid-cols-3 gap-3">
      <Field label="Repeat">
        <StyledSelect ariaLabel="Repeat" options={FREQUENCIES} value={frequency} onChange={(value) => onChange({ frequency: value as Frequency })} />
      </Field>
      {frequency === "once" && <Field label={`Time${zone}`}>
        <input type="datetime-local" aria-label="Time" value={draft.runAt} onChange={(event) => onChange({ runAt: event.target.value })} className={INPUT_CLASS} />
      </Field>}
      {frequency === "interval" && <>
        <Field label="Every">
          <input type="number" min={1} aria-label="Every" value={draft.every} onChange={(event) => onChange({ every: event.target.value })} className={INPUT_CLASS} />
        </Field>
        <Field label="Unit">
          <StyledSelect ariaLabel="Unit" options={UNITS} value={draft.unit} onChange={(value) => onChange({ unit: value as ScheduleDraft["unit"] })} />
        </Field>
      </>}
      {hasDay && <Field label="Day">
        <StyledSelect ariaLabel="Day" options={WEEKDAYS} value={draft.weekday} onChange={(weekday) => onChange({ weekday })} />
      </Field>}
      {frequency === "monthly" && <Field label="Day of the month">
        <StyledSelect ariaLabel="Day of the month" options={MONTH_DAY_OPTIONS} value={draft.monthDay} onChange={(monthDay) => onChange({ monthDay })} />
      </Field>}
      {hasTime && <Field label={`Time${zone}`}>
        <input type="time" aria-label="Time" value={draft.time} onChange={(event) => onChange({ time: event.target.value })} className={INPUT_CLASS} />
      </Field>}
      {frequency === "cron" && <Field label={`Expression${zone}`}>
        <input aria-label="Expression" value={draft.cron} onChange={(event) => onChange({ cron: event.target.value })} className={`${INPUT_CLASS} font-mono`} />
      </Field>}
    </div>
  )
}
