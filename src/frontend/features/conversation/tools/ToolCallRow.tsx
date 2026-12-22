// Ported from kahme247/ompweb components/MessageView.tsx (MIT, Copyright (c) 2026 agegr).
// The default tool row of the Pi transcript and the chat: status, tool and preview; expanded the input, the output and
// the calls the tool made while it ran (`call.nestedCalls`, e.g. a codemode script's), of any tool.
// - `code` replaces the `$ …` line and the full input by highlighted code (a codemode script, `CodemodeTool.tsx`)
// - Memoized by `sameRow`: a new prop must be compared there
"use client"

import { CodeBlock } from "@gigachad/chat-ui"
import { memo, useId, useState, type MouseEvent, type ReactNode } from "react"
import { Bot, Check, CheckSquare, ChevronDown, CircleAlert, CircleSlash, Code2, FileEdit, FileText, Globe, LoaderCircle, Search, Terminal, Wrench, type LucideIcon } from "lucide-react"
import type { ToolDisplay } from "./renderers"
import type { TextContent, ToolCall, ToolRun } from "./types"
import { getResultDiff, PairedDiffResult, PairedResult } from "./DiffView"
import {
  formatDuration,
  formatToolCommand,
  getTodoSummary,
  getToolCategory,
  getToolFilePath,
  getToolPreview,
  hasUrlScheme,
  readTargetWebUrl,
  safeJson,
  type ToolCategory,
} from "./format"
import { Collapse } from "@/components/ui/Collapse"
import { useThemeName } from "@/hooks/useThemeName"
import { nestedCallState, type NestedCallState, type NestedToolCall } from "@/lib/domain/threads"
import "@gigachad/chat-ui/code.css"
import "./tools.css"

interface ToolCallRowProps {
  call: ToolCall
  run?: ToolRun
  streaming?: boolean
  onOpenFile?: (path: string) => void
  /** Label and icon in place of the raw tool name and category icon; Pi's own tools have none. */
  display?: ToolDisplay
  /** Stage timeline beside the name, e.g. the chat's ticking stages. Compared by identity: keep it stable while the call's run is. */
  stages?: ReactNode
  /** The input as highlighted code, in place of the `$ …` line and the full input. */
  code?: { text: string; language: string }
}

const CATEGORY_ICONS: Record<ToolCategory, LucideIcon> = {
  read: FileText,
  search: Search,
  edit: FileEdit,
  terminal: Terminal,
  todo: CheckSquare,
  task: Bot,
  code: Code2,
  web: Globe,
  other: Wrench,
}

/** What the preview text does when activated: open a workspace file, open a web page, or nothing. */
type PreviewTarget = { kind: "file"; path: string } | { kind: "web"; url: string } | null

/** Clickable target of a read/edit/write preview; other URL schemes (`local://`, ...) are not openable. */
function getPreviewTarget(call: ToolCall, canOpenFile: boolean): PreviewTarget {
  const rawPath = getToolFilePath(call)
  if (!rawPath) return null
  if (hasUrlScheme(rawPath)) {
    const url = readTargetWebUrl(rawPath)
    return url ? { kind: "web", url } : null
  }
  // Strip only a trailing `:<line>` suffix, a drive-letter colon is never one.
  return canOpenFile ? { kind: "file", path: rawPath.replace(/:\d+$/, "") } : null
}

// Streaming re-parses tool call arguments every frame, so compare the small argument objects shallowly.
function sameRow(prev: ToolCallRowProps, next: ToolCallRowProps): boolean {
  return prev.call.id === next.call.id
  && prev.call.name === next.call.name
  && argumentsShallowEqual(prev.call.arguments, next.call.arguments)
  && prev.run === next.run
  && prev.streaming === next.streaming
  && prev.onOpenFile === next.onOpenFile
  && prev.display?.label === next.display?.label
  && prev.display?.icon === next.display?.icon
  && prev.stages === next.stages
  && prev.call.nestedCalls === next.call.nestedCalls
  && prev.code?.text === next.code?.text
  && prev.code?.language === next.code?.language
}

/** Whether two argument objects hold the same values by identity. */
function argumentsShallowEqual(a: Record<string, unknown>, b: Record<string, unknown>): boolean {
  if (a === b) return true
  const keysA = Object.keys(a)
  return keysA.length === Object.keys(b).length && keysA.every((key) => a[key] === b[key])
}

const NESTED_CALL_LABELS: Record<NestedCallState, string> = { succeeded: "succeeded", failed: "failed", unfinished: "not finished" }

function NestedCallIndicator({ state }: { state: NestedCallState }) {
  switch (state) {
    case "succeeded": return <Check size={12} strokeWidth={2} />
    case "failed": return <CircleAlert size={12} strokeWidth={1.8} />
    case "unfinished": return <CircleSlash size={12} strokeWidth={1.8} className="pi-activity-row-idle" />
  }
}

/** Each nested call's depth below the row's own call: 0 for a call the row's tool made itself. */
function nestedCallDepths(calls: readonly NestedToolCall[]): Map<string, number> {
  const depths = new Map<string, number>()
  for (const call of calls) depths.set(call.callId, (depths.get(call.parentCallId) ?? -1) + 1)
  return depths
}

/** The calls the tool made, in start order: how each ended, its tool, its arguments when kept, a failure's error text. */
function NestedCalls({ calls }: { calls: readonly NestedToolCall[] }) {
  const depths = nestedCallDepths(calls)
  return (
    <section className="pi-tool-call-nested" aria-label="Calls">
      <div className="pi-tool-call-nested-title">Calls · {calls.length}</div>
      <ol>
        {calls.map((call) => {
          const state = nestedCallState(call)
          const argumentsText = call.args === null ? "arguments not kept" : safeJson(call.args).replace(/\s*\n\s*/g, " ")
          return (
            <li key={call.callId} data-nested-call={call.callId} data-state={state} style={{ paddingLeft: `${depths.get(call.callId)! * 14}px` }}>
              <div className="pi-tool-call-nested-line">
                <span className="pi-activity-row-indicator" data-error={state === "failed" || undefined} aria-hidden>
                  <NestedCallIndicator state={state} />
                </span>
                <span className="sr-only">{NESTED_CALL_LABELS[state]}</span>
                <span className="pi-activity-row-tool" data-error={state === "failed" || undefined}>{call.toolName}</span>
                <code className="pi-tool-call-nested-arguments" data-dropped={call.args === null || undefined}>{argumentsText}</code>
              </div>
              {state === "failed" && call.result!.content && <pre className="pi-tool-call-nested-error">{call.result!.content}</pre>}
            </li>
          )
        })}
      </ol>
    </section>
  )
}

/** The input as highlighted code in the app's theme. */
function InputCode({ code }: { code: NonNullable<ToolCallRowProps["code"]> }) {
  return <div className="pi-tool-call-code"><CodeBlock codeString={code.text} language={code.language} theme={useThemeName()} /></div>
}

/** One collapsible activity row for a Pi tool call: status, tool, preview, duration; expanded shows input, output and nested calls. */
export const ToolCallRow = memo(function ToolCallRow({ call, run, streaming = false, onOpenFile, display, stages, code }: ToolCallRowProps) {
  const isRunning = run?.running === true
  const isError = run?.isError === true
  const isDone = run !== undefined && !isRunning
  // Edits and tool images are always shown; a click on the header overrides that.
  const [userToggled, setUserToggled] = useState<boolean | null>(null)
  const [inputExpanded, setInputExpanded] = useState(false)
  // A call seen running draws its check when it ends; history shows the check at once
  const [ran, setRan] = useState(isRunning)
  if (isRunning && !ran) setRan(true)
  const detailsId = useId()
  const inputId = useId()

  const content = run?.result?.content ?? []
  const resultText = run?.result ? content.filter((block): block is TextContent => block.type === "text").map((block) => block.text).join("\n") : null
  const lastLine = isRunning ? (resultText ?? "").trimEnd().split("\n").at(-1)?.trim() : undefined
  // Images are not shown here: the thread transcript (`lib/client/state/transcript.ts`) carries tool images as result images, shown outside the fold
  const hasImages = content.some((block) => block.type === "image")
  const resultIsEmpty = resultText !== null && (resultText.trim() === "" || resultText.trim() === "(no output)")
  const alwaysOpen = getToolCategory(call.name) === "edit"
  const isOpen = userToggled ?? alwaysOpen
  const resultDiff = isOpen && isDone && !isError ? getResultDiff(run.result?.details) : null

  const category = getToolCategory(call.name)
  const ToolIcon = display?.icon ?? CATEGORY_ICONS[category]
  const todoSummary = category === "todo" ? getTodoSummary(call.arguments) : null
  const preview = getToolPreview(call)
  const previewTarget = getPreviewTarget(call, onOpenFile !== undefined)
  const status = isError ? "failed" : isDone ? "done" : isRunning || streaming ? "running" : "not run"

  const openPreviewTarget = (event: MouseEvent) => {
    event.stopPropagation()
    if (previewTarget?.kind === "file") onOpenFile?.(previewTarget.path)
    else if (previewTarget?.kind === "web") window.open(previewTarget.url, "_blank", "noopener,noreferrer")
  }

  return (
    <div className="pi-activity-row" data-activity-operation="true" data-status={status}>
      {/* Clicks anywhere on the header toggle; the trigger button's own click (mouse or keyboard) bubbles here. */}
      <div className="pi-activity-row-header" onClick={() => setUserToggled(!isOpen)}>
        <button
          type="button"
          className="pi-activity-row-trigger"
          data-fill={previewTarget ? undefined : "true"}
          aria-expanded={isOpen}
          aria-controls={detailsId}
        >
          <span className="pi-activity-row-indicator" data-error={isError || undefined} aria-hidden>
            {isError ? (
              <CircleAlert size={12} strokeWidth={1.8} />
            ) : isDone ? (
              <Check size={12} strokeWidth={2} className={ran ? "pi-activity-row-check-draw" : undefined} />
            ) : isRunning || streaming ? (
              <LoaderCircle size={12} strokeWidth={1.8} className="pi-activity-row-spinner" />
            ) : (
              <CircleSlash size={12} strokeWidth={1.8} className="pi-activity-row-idle" />
            )}
          </span>
          <span className="sr-only">{status}</span>
          <span className="pi-activity-tool-icon" data-category={category} aria-hidden>
            <ToolIcon size={12} strokeWidth={1.8} />
          </span>
          <span className="pi-activity-row-tool" data-error={isError || undefined}>{display?.label ?? call.name}</span>
          {stages != null && <span className="pi-activity-row-stages">{stages}</span>}
          {!previewTarget && <span className="pi-activity-row-preview">{preview}</span>}
        </button>
        {previewTarget && (
          <button type="button" className="pi-activity-row-preview pi-activity-file-link" onClick={openPreviewTarget}>
            {preview}
          </button>
        )}
        {isDone && run.durationMs !== undefined && (
          <span className="pi-activity-row-duration">{formatDuration(run.durationMs)}</span>
        )}
        <ChevronDown size={12} strokeWidth={1.8} aria-hidden className="pi-activity-row-chevron" data-expanded={isOpen || undefined} />
      </div>
      {!isOpen && isRunning && lastLine && <div className="pi-tool-call-live-tail" data-tool-live-tail="true">{lastLine}</div>}
      <Collapse open={isOpen} id={detailsId} className="pi-tool-call-details" data-error={isError || undefined}>
        {code ? <InputCode code={code} /> : (
          <>
            <div className="pi-tool-call-command">
              <span className="pi-tool-call-command-prompt" aria-hidden>$</span>
              <code>{formatToolCommand(call)}</code>
              <button
                type="button"
                className="pi-tool-call-input-toggle"
                aria-expanded={inputExpanded}
                aria-controls={inputId}
                onClick={() => setInputExpanded((value) => !value)}
              >
                {inputExpanded ? "Collapse input" : "Show full input"}
              </button>
            </div>
            <div id={inputId} hidden={!inputExpanded} className="pi-tool-call-input">
              {inputExpanded && (Object.keys(call.arguments).length > 0 ? (
                <dl>
                  {Object.entries(call.arguments).map(([key, value]) => (
                    <div key={key}>
                      <dt>{key}</dt>
                      <dd><pre>{typeof value === "string" ? value : safeJson(value)}</pre></dd>
                    </div>
                  ))}
                </dl>
              ) : <pre>{safeJson(call.arguments)}</pre>)}
            </div>
          </>
        )}
        {todoSummary && (
          <div className="pi-tool-call-todo-badge">
            <span className="pi-todo-op-tag" data-op={todoSummary.op}>{todoSummary.action}</span>
            <span className="pi-todo-task-name">{todoSummary.task ?? todoSummary.label}</span>
          </div>
        )}
        {isRunning && (resultText ?? "").trim() === "" ? (
          // No output yet: say so instead of "(no output)", which would claim the tool finished with nothing.
          <div className="pi-tool-call-running" data-tool-running="true">Running…</div>
        ) : run?.result ? (
          resultDiff ? (
            <PairedDiffResult text={resultDiff} />
          ) : (
            <>
              {!(resultIsEmpty && hasImages) && (
                <PairedResult text={resultText ?? ""} isEmpty={resultIsEmpty} isError={isError} />
              )}
            </>
          )
        ) : null}
        {call.nestedCalls && call.nestedCalls.length > 0 && <NestedCalls calls={call.nestedCalls} />}
      </Collapse>
    </div>
  )
}, sameRow)
