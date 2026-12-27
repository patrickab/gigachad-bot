// A `factory` tool call in a Pi transcript: its verb and params, then its result as a card, a rendered answer or text.
// - `VERBS` names only actions the factory still offers; an action without a verb (an old transcript's) shows its raw name
// - A result with a card (`details.card`, the thread item's `result.card`) shows the card, else the result text; calls served
//   by the factory's tool server carry none
"use client"

import type { ReactNode } from "react"
import { Factory } from "lucide-react"
import { Disclosure } from "@/components/ui/Disclosure"
import { isRecord } from "@/lib/utils"
import { factoryCard } from "./factoryCard"
import { ConventionalTitleCells } from "./FactoryCard"
import { FactoryEvent } from "./factoryView"
import { registerToolRenderer } from "./renderers"
import { PairedResult } from "@/features/conversation/tools/DiffView"
import { RowFigures } from "@/features/conversation/tools/RowFigures"
import { runResultText, ToolRowFrame } from "@/features/conversation/tools/ToolRowFrame"
import { WholeOutput } from "@/components/content/WholeOutput"
import type { ToolRun } from "./types"

/** The details of a factory or memory row, spaced inside the frame's panel. */
export function RowDetails({ children }: { children: ReactNode }) {
  return <div className="space-y-1 px-2 py-1.5 text-[11px]">{children}</div>
}

/** The run's result behind a collapsed `Result` disclosure: plain text, or `render` of it. */
export function ResultDisclosure({ run, render }: { run: ToolRun | undefined; render?: (text: string) => ReactNode }) {
  const text = runResultText(run)
  if (text === null || run?.running) return null
  const isEmpty = text.trim() === ""
  return (
    <Disclosure summary="Result">
      <WholeOutput text={text} shortened={run?.result?.shortened}>
        {(wholeText) => render && !isEmpty && !run?.isError ? render(wholeText) : <PairedResult text={wholeText} isEmpty={isEmpty} isError={run?.isError === true} />}
      </WholeOutput>
    </Disclosure>
  )
}

const VERBS: Record<string, string> = {
  "waves.start": "start wave", "waves.add": "add tasks", "waves.get": "wave", "waves.list": "waves",
  "waves.retry": "retry wave",
  "waves.cancel": "cancel wave", "waves.remove": "remove wave",
  "tasks.start": "start task", "tasks.message": "message", "waves.message": "message orchestrator", "plans.get": "plan", "tasks.get": "task", "tasks.list": "tasks",
  "tasks.wait": "wait", "tasks.timeline": "timeline", "tasks.diff": "diff",
  "tasks.retry": "retry task", "tasks.cancel": "cancel task", "tasks.remove": "remove task",
  "settings.get": "settings", "settings.set": "set settings", "models.get": "models", "models.set": "set models",
  "config.get": "config", "config.write": "write config", "config.form": "setup form", "config.save": "save setup", "repos.list": "repos", "repos.add": "add repo",
  "branches.list": "branches",
}

/** Long text fields shown behind a disclosure of their own, with their label per action. */
function longTextLabel(action: string, key: string): string | null {
  if (key === "request") return action.startsWith("waves.") ? "Reviewer instructions" : "Request"
  if (key === "text") return action === "tasks.message" || action === "waves.message" ? "Message" : action === "config.write" ? "factory.yaml" : "Text"
  return null
}

interface WaveTask { key: string; title: string; model?: unknown; after?: unknown }

const isWaveTask = (value: unknown): value is WaveTask => isRecord(value) && typeof value.key === "string" && typeof value.title === "string"
const shortId = (value: unknown): string | undefined => (typeof value === "string" && value ? value.slice(0, 8) : undefined)
const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? "" : "s"}`

/** A parameter's value as one line: lists joined, objects as `key: value` pairs. */
function formatValue(value: unknown): string {
  if (value === null || value === undefined) return ""
  if (Array.isArray(value)) return value.map(formatValue).join(", ")
  if (isRecord(value)) return Object.entries(value).map(([key, inner]) => `${key}: ${formatValue(inner)}`).join(", ")
  return String(value)
}

/** The collapsed row's text after the verb: the tag, title or short id the call names, and a wave's task count. */
function factorySummary(action: string, params: Record<string, unknown>, tasks: WaveTask[] | null): string {
  const verb = VERBS[action] ?? action
  const ids = Array.isArray(params.ids) ? params.ids.map(shortId).filter(Boolean).join(", ") : undefined
  const named = [params.tag, params.title].find((value): value is string => typeof value === "string" && value !== "")
    ?? shortId(params.id) ?? shortId(params.wave) ?? (ids || undefined)
    ?? (typeof params.plan === "string" && params.plan ? params.plan : undefined)
  return [verb, named, tasks ? plural(tasks.length, "task") : undefined].filter(Boolean).join(" · ")
}

function WaveTaskLines({ tasks }: { tasks: WaveTask[] }) {
  return (
    <div className="grid grid-cols-[auto_auto_auto_minmax(0,1fr)_auto] gap-x-3 text-ink-muted">
      {tasks.map((task) => {
        const after = Array.isArray(task.after) ? task.after.filter((key) => typeof key === "string") : []
        return (
          <div key={task.key} className="contents" data-wave-task={task.key}>
            <span className="text-ink">{task.key}</span>
            <span>{typeof task.model === "string" && task.model ? task.model : "big"}</span>
            <ConventionalTitleCells title={task.title} />
            <span className="text-ink-subtle">{after.length > 0 ? `after ${after.join(", ")}` : ""}</span>
          </div>
        )
      })}
    </div>
  )
}

/**
 * The `factory` tool's row: a verb for the action and what it names, the result's first line at the right; opened,
 * the parameters as a short list, a wave's tasks one line each, long text and the result behind disclosures.
 * A settled result with a card (`details.card`) shows the card instead, its text being the result's.
 */
registerToolRenderer("factory", (call, run, next) => {
  const card = run?.result && !run.running && !run.isError ? factoryCard(run.result.details) : null
  if (card) return <FactoryEvent card={card} text={runResultText(run) ?? ""} />
  const { action, ...params } = isRecord(call.arguments) ? call.arguments : {}
  if (typeof action !== "string" || action === "") return next()
  if (params.tasks !== undefined && !(Array.isArray(params.tasks) && params.tasks.every(isWaveTask))) return next()
  const tasks = Array.isArray(params.tasks) ? (params.tasks as WaveTask[]) : null
  const firstLine = runResultText(run)?.trim().split("\n")[0]
  const fields = Object.entries(params).filter(([key, value]) => key !== "title" && key !== "tasks" && longTextLabel(action, key) === null && formatValue(value) !== "")
  const longTexts = Object.entries(params).flatMap(([key, value]) => {
    const label = longTextLabel(action, key)
    return label && typeof value === "string" && value.trim() ? [{ key, label, value }] : []
  })
  const showsFirstLine = run !== undefined && !run.running && Boolean(firstLine)
  return (
    <ToolRowFrame
      run={run}
      icon={Factory}
      name="factory"
      preview={factorySummary(action, params, tasks)}
      trailing={showsFirstLine
        ? <span className={`pi-activity-row-duration max-w-[45%] truncate ${run?.isError ? "text-danger" : ""}`}>{firstLine}</span>
        : <RowFigures run={run} />}
    >
      <RowDetails>
        {typeof params.title === "string" && params.title && <p className="text-ink">{params.title}</p>}
        {tasks && tasks.length > 0 && <WaveTaskLines tasks={tasks} />}
        {fields.length > 0 && (
          <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 text-ink-muted">
            {fields.map(([key, value]) => (
              <div key={key} className="contents">
                <dt className="text-ink-subtle">{key}</dt>
                <dd className="m-0 break-words">{formatValue(value)}</dd>
              </div>
            ))}
          </dl>
        )}
        {longTexts.map(({ key, label, value }) => (
          <Disclosure key={key} summary={label}>
            <pre className="m-0 whitespace-pre-wrap break-words pl-5 font-sans text-xs text-ink-muted">{value}</pre>
          </Disclosure>
        ))}
        <ResultDisclosure run={run} />
      </RowDetails>
    </ToolRowFrame>
  )
})
