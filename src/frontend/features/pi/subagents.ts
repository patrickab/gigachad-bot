/**
 * The subagent roster's data over a thread's items (contract thread-view, "Subagents"), folded into one row per child.
 *
 * - Background children: the latest `widget/subagent-async` item (`PI_SUBAGENT_ASYNC_JSON:` snapshot of the user's pi-subagents
 *   extension). Agent, state, current tool and times, no tokens or cost
 * - Foreground children: the `subagent` tool call's `details` (`progress[]` while running, `results[]` once done), with tokens and cost
 * - Harness children: one row per harness `subagent` item; `useThreadSubagents.ts` feeds the live transcript
 * - Inspect: a background child's `/subagents-inspect-rpc` reply arrives as a `widget/subagent-inspect` item of the thread
 *   (`PI_SUBAGENT_INSPECT_JSON:`); a harness child's detail is read from its own thread's items
 * - Every field is optional and read leniently, unknown ones are ignored
 * - The formatters render an unknown number as `UNKNOWN_MARK` (`formatKnown` of `@/lib/domain/factory`)
 */
import { formatDuration as formatRunDuration } from "@/features/conversation/tools/format"
import { formatKnown, type MaybeKnown } from "@/lib/domain/factory"
import { isRecord } from "@/lib/utils"
import type { Json as ThreadJson, ThreadItem, ThreadStatus, Transcript } from "@/lib/client"

const ASYNC_PREFIX = "PI_SUBAGENT_ASYNC_JSON:"
const INSPECT_PREFIX = "PI_SUBAGENT_INSPECT_JSON:"

export type SubagentStatus = "queued" | "running" | "done" | "failed" | "stopped"

export const isActive = (status: SubagentStatus) => status === "queued" || status === "running"

export interface SubagentRow {
  id: string
  agent: string
  task?: string
  status: SubagentStatus
  /** The tool the child runs now. */
  tool?: string
  tokens?: number
  cost?: number
  startedAt?: number
  endedAt?: number
  /** Elapsed time a foreground child reported, for children without `startedAt`. */
  durationMs?: number
  /** A foreground child's final or latest output. */
  output?: string
  /** Set for background children: what `/subagents-inspect-rpc` takes. */
  inspect?: { asyncId: string; childId?: string }
}

/** `/subagents-inspect-rpc` reply, the parts the roster shows. */
export interface InspectReply {
  requestId: string
  task?: string
  finalOutput?: string
  messages?: { role: string; kind: string; text: string; name?: string; isError?: boolean }[]
  error?: { code: string; message: string }
}

type Json = Record<string, unknown>

export const str = (value: unknown): string | undefined => typeof value === "string" && value ? value : undefined
const num = (value: unknown): number | undefined => typeof value === "number" && Number.isFinite(value) ? value : undefined

function parsePrefixed(lines: readonly string[] | undefined, prefix: string): Json | null {
  const line = lines?.find((candidate) => candidate.startsWith(prefix))
  if (!line) return null
  try {
    const parsed: unknown = JSON.parse(line.slice(prefix.length))
    return isRecord(parsed) ? parsed : null
  } catch {
    return null
  }
}

const ASYNC_STATUS: Record<string, SubagentStatus> = {
  queued: "queued", running: "running", complete: "done", failed: "failed", rejected: "failed", partial: "stopped", paused: "stopped", stopped: "stopped",
}

/** Leaf children of a snapshot node: a run with steps or nested runs stands for them, host monitor steps are no children. */
function asyncLeaves(node: Json, asyncId: string, top: boolean): SubagentRow[] {
  if (node.kind === "host-step") return []
  const children = Array.isArray(node.children) ? node.children.filter(isRecord) : []
  if (children.length > 0) return children.flatMap((child) => asyncLeaves(child, asyncId, false))
  const id = str(node.id)
  if (!id) return []
  const activity = isRecord(node.activity) ? node.activity : {}
  const label = str(node.label)
  return [{
    id: `async:${asyncId}:${top ? "" : id}`,
    agent: str(node.agent) ?? label ?? "subagent",
    task: str(node.progressText),
    status: ASYNC_STATUS[String(node.state)] ?? "running",
    tool: str(activity.currentTool),
    startedAt: num(node.startedAt),
    endedAt: num(node.endedAt),
    inspect: { asyncId, ...(top ? {} : { childId: id }) },
  }]
}

/** The background children of the `subagent-async` widget's lines, in snapshot order. */
export function rowsFromAsyncWidget(lines: readonly string[] | undefined): SubagentRow[] {
  const snapshot = parsePrefixed(lines, ASYNC_PREFIX)
  if (!snapshot || !Array.isArray(snapshot.runs)) return []
  return snapshot.runs.filter(isRecord).flatMap((run) => {
    const asyncId = str(run.id)
    return asyncId ? asyncLeaves(run, asyncId, true) : []
  })
}

const PROGRESS_STATUS: Record<string, SubagentStatus> = { pending: "queued", running: "running", detached: "running", completed: "done", failed: "failed" }

function resultStatus(result: Json): SubagentStatus {
  if (result.stopped === true || result.interrupted === true) return "stopped"
  return result.exitCode === 0 && !str(result.error) ? "done" : "failed"
}

function resultOutput(result: Json): string | undefined {
  return str(result.finalOutput) ?? str(result.error)
}

/** The foreground children of one `subagent` tool call, from its (partial or final) `details`. */
export function rowsFromToolDetails(toolCallId: string, details: unknown, running: boolean): SubagentRow[] {
  if (!isRecord(details) || details.mode === "management") return []
  const results = Array.isArray(details.results) ? details.results.filter(isRecord) : []
  const progress = Array.isArray(details.progress) ? details.progress.filter(isRecord) : []
  const byIndex = new Map(progress.map((entry, position) => [num(entry.index) ?? position, entry]))
  const finished = results.filter((result) => str(result.agent)).map((result, position): SubagentRow => {
    const live = isRecord(result.progress) ? result.progress : byIndex.get(num(result.index) ?? position)
    const usage = isRecord(result.usage) ? result.usage : {}
    const tokens = (num(usage.input) ?? 0) + (num(usage.output) ?? 0)
    return {
      id: `fg:${toolCallId}:${num(result.index) ?? position}`,
      agent: str(result.agent)!,
      task: str(result.task),
      // A result row of a call still running is a child that has not finished yet
      status: running && !live?.status ? "running" : resultStatus(result),
      tokens: tokens || num(live?.tokens),
      cost: num(usage.cost),
      durationMs: num(live?.durationMs),
      output: resultOutput(result),
    }
  })
  const done = new Set(finished.map((row) => row.id))
  const live = progress.filter((entry) => str(entry.agent)).map((entry, position): SubagentRow => {
    const recent = Array.isArray(entry.recentOutput) ? entry.recentOutput.filter((line): line is string => typeof line === "string").join("\n") : undefined
    return {
      id: `fg:${toolCallId}:${num(entry.index) ?? position}`,
      agent: str(entry.agent)!,
      task: str(entry.task),
      status: PROGRESS_STATUS[String(entry.status)] ?? "running",
      tool: str(entry.currentTool),
      tokens: num(entry.tokens),
      durationMs: num(entry.durationMs),
      output: recent || undefined,
    }
  }).filter((row) => !done.has(row.id))
  return [...finished, ...live]
}

const SUBAGENT_TOOL = "subagent"
const ASYNC_WIDGET_TYPE = "widget/subagent-async"

/** The `details` of a tool result's output, sent as Pi's result JSON `{content, details}`. */
function toolResultDetails(output: string): unknown {
  try {
    const parsed: unknown = JSON.parse(output)
    return isRecord(parsed) ? parsed.details : undefined
  } catch {
    return undefined
  }
}

function widgetLines(payload: ThreadJson): string[] | undefined {
  if (!isRecord(payload) || !Array.isArray(payload.lines)) return undefined
  return payload.lines.filter((line): line is string => typeof line === "string")
}

/** What a thread's rows are made of. */
type RowsSource = Pick<Transcript, "items" | "status">

export const isTurnInProgress = (status: ThreadStatus) => status === "running" || status === "waiting"

/** The items of the turn that runs now: those after its user message, none while the thread is idle or failed. */
function runningTurnItems(transcript: RowsSource): ReadonlySet<ThreadItem> {
  if (!isTurnInProgress(transcript.status)) return new Set()
  const turnStart = transcript.items.findLastIndex((item) => item.kind === "user")
  return new Set(transcript.items.slice(turnStart + 1))
}

/**
 * The roster's rows for a thread's transcript: background children of the latest `widget/subagent-async` item, foreground
 * children of `subagent` tool calls (running until their result arrives), then one row per harness `subagent` item.
 */
export function rowsFromThreadItems(transcript: RowsSource): SubagentRow[] {
  const { items } = transcript
  const asyncWidget = items.findLast((item) => item.kind === "harness" && item.harness === "pi" && item.type === ASYNC_WIDGET_TYPE)
  const background = asyncWidget?.kind === "harness" ? rowsFromAsyncWidget(widgetLines(asyncWidget.payload)) : []
  const foreground = items.flatMap((item) => {
    if (item.kind !== "toolCall" || item.toolName !== SUBAGENT_TOOL) return []
    const details = item.result ? toolResultDetails(item.result.content) : undefined
    return rowsFromToolDetails(item.callId, details, item.result === undefined)
  })
  const inRunningTurn = runningTurnItems(transcript)
  const harnessChildren = items.flatMap((item): SubagentRow[] => {
    if (item.kind !== "subagent") return []
    const status = inRunningTurn.has(item) ? "running" : "done"
    return [{ id: item.childThreadId ?? item.itemId, agent: item.label, status }]
  })
  return [...background, ...foreground, ...harnessChildren]
}

/** Rows shown and the ids the user dismissed (or the next run cleared), which stay out. */
export interface Roster {
  rows: SubagentRow[]
  dismissed: ReadonlySet<string>
}

export const EMPTY_ROSTER: Roster = { rows: [], dismissed: new Set() }

/**
 * Fold the current rows into the roster: known rows update in place, new ones append, dismissed ones stay out.
 * A row that was active and is gone from the sources (its widget retracted) finished, its end is unknown.
 */
export function mergeRoster(roster: Roster, current: readonly SubagentRow[], now = Date.now()): Roster {
  const live = new Map(current.filter((row) => !roster.dismissed.has(row.id)).map((row) => [row.id, row]))
  const rows = roster.rows.map((row) => {
    const next = live.get(row.id)
    live.delete(row.id)
    if (next) return next
    return isActive(row.status) ? { ...row, status: "done" as const, tool: undefined, endedAt: now } : row
  })
  return { ...roster, rows: [...rows, ...live.values()] }
}

export function dismissRows(roster: Roster, ids: readonly string[]): Roster {
  const hidden = new Set(ids)
  return { rows: roster.rows.filter((row) => !hidden.has(row.id)), dismissed: new Set([...roster.dismissed, ...ids]) }
}

/** The finished rows go (dismissed, the user clears them or the next run starts). */
export function dismissFinished(roster: Roster): Roster {
  return dismissRows(roster, roster.rows.filter((row) => !isActive(row.status)).map((row) => row.id))
}

/** Elapsed milliseconds of a row at `now`, if known. */
export function elapsedMs(row: SubagentRow, now: number): number | undefined {
  if (row.startedAt !== undefined) return Math.max(0, (row.endedAt ?? (isActive(row.status) ? now : row.startedAt)) - row.startedAt)
  return row.durationMs
}

/** Whole seconds below a minute, from there on as the tool rows write it. */
export function formatDuration(ms: MaybeKnown): string {
  return formatKnown(ms, (known) => {
    const seconds = Math.round(known / 1000)
    return seconds < 60 ? `${seconds}s` : formatRunDuration(known)
  })
}

export function formatTokens(count: MaybeKnown): string {
  return formatKnown(count, (known) => {
    if (known >= 1_000_000) return `${(known / 1_000_000).toFixed(1)}M`
    return known >= 1_000 ? `${(known / 1_000).toFixed(1)}k` : String(Math.round(known))
  })
}

export function formatCost(cost: MaybeKnown): string {
  return formatKnown(cost, (known) => `$${known < 0.01 ? known.toFixed(4) : known.toFixed(2)}`)
}

export const INSPECT_COMMAND = "subagents-inspect-rpc"

/** The arguments of `/subagents-inspect-rpc` for `requestId` and a row's target. */
export function inspectCommandArgs(requestId: string, target: NonNullable<SubagentRow["inspect"]>): string {
  return [requestId, target.asyncId, target.childId].filter(Boolean).join(" ")
}

const INSPECT_WIDGET_TYPE = "widget/subagent-inspect"

/** The inspect reply for `requestId` among a thread's `widget/subagent-inspect` items, null until it arrived. */
export function inspectReplyInItems(items: readonly ThreadItem[], requestId: string): InspectReply | null {
  for (const item of items) {
    if (item.kind !== "harness" || item.harness !== "pi" || item.type !== INSPECT_WIDGET_TYPE) continue
    const reply = parseInspectReply(widgetLines(item.payload))
    if (reply?.requestId === requestId) return reply
  }
  return null
}

/** Messages a harness child's detail shows: its latest ones, like the extension's transcript window. */
const CHILD_THREAD_WINDOW = 20
const TOOL_ARGS_PREVIEW_CHARS = 200

type InspectMessage = NonNullable<InspectReply["messages"]>[number]

function inspectMessageOf(item: ThreadItem): InspectMessage[] {
  switch (item.kind) {
    case "user":
    case "assistant":
      return item.text ? [{ role: item.kind, kind: "text", text: item.text }] : []
    case "toolCall":
      return [{ role: "tool", kind: "toolCall", name: item.toolName, text: JSON.stringify(item.args).slice(0, TOOL_ARGS_PREVIEW_CHARS), isError: item.result?.isError }]
    default:
      return []
  }
}

/** A harness child's task (its first user message) and latest messages, read from its own thread's items. */
export function inspectReplyFromThreadItems(childThreadId: string, items: readonly ThreadItem[]): InspectReply {
  const taskIndex = items.findIndex((item) => item.kind === "user")
  const taskItem = items[taskIndex]
  const task = taskItem?.kind === "user" ? taskItem.text : undefined
  const messages = items.filter((_, index) => index !== taskIndex).flatMap(inspectMessageOf).slice(-CHILD_THREAD_WINDOW)
  return { requestId: childThreadId, task, messages }
}

/** The inspect reply a `subagent-inspect` widget carries, null for any other lines. */
export function parseInspectReply(lines: readonly string[] | undefined): InspectReply | null {
  const reply = parsePrefixed(lines, INSPECT_PREFIX)
  const requestId = str(reply?.requestId)
  // SAFETY: the reply is versioned JSON from the extension, every InspectReply field but `requestId` (checked here) is optional and read leniently
  return reply && requestId ? reply as unknown as InspectReply : null
}
