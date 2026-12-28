// Ported from kahme247/ompweb components/MessageView.tsx (MIT, Copyright (c) 2026 agegr).
// The default row of a tool call: status, tool and preview; expanded the input, the output and the calls the tool made.
"use client"

import { CodeBlock } from "@gigachad/chat-ui"
import { memo, useId, useMemo, useState, type ReactNode } from "react"
import { Bot, Check, CheckSquare, CircleAlert, CircleSlash, Code2, FileEdit, FileText, Globe, Search, Terminal, Wrench, type LucideIcon } from "lucide-react"
import type { ToolDisplay } from "./renderers"
import type { ToolCall, ToolRun } from "./types"
import { DiffView, FileText as FileTextView, getResultDiff, PairedResult, ShellCommand } from "./DiffView"
import {
  formatToolCommand,
  getTodoSummary,
  getToolCategory,
  getToolFilePath,
  getToolLabel,
  getToolPreview,
  getWrittenText,
  hasUrlScheme,
  readTargetWebUrl,
  safeJson,
  shellOutcome,
  type ToolCategory,
} from "./format"
import { RowFigures } from "./RowFigures"
import { diffStats, editPreview, parseToolDiff } from "./patch"
import { runResultText, ToolRowFrame } from "./ToolRowFrame"
import { WholeOutput } from "@/components/content/WholeOutput"
import { useThemeName } from "@/hooks/useThemeName"
import { comparePropsBy } from "@/lib/utils"
import { nestedCallDepths, nestedCallState, type NestedCallState, type NestedToolCall } from "@/lib/domain/threads"
import "@gigachad/chat-ui/code.css"

interface ToolCallRowProps {
  call: ToolCall
  run?: ToolRun
  streaming?: boolean
  onOpenFile?: (path: string) => void
  display?: ToolDisplay
  /** Stage timeline beside the name. Compared by identity: keep it stable while the call's run is. */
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

type PreviewTarget = { kind: "file"; path: string } | { kind: "web"; url: string } | null

/** What a click on the preview of a read, edit or write opens; other URL schemes (`local://`, ...) are not openable. */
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

function isSameCall(previous: ToolCall, next: ToolCall): boolean {
  return previous.id === next.id
    && previous.name === next.name
    && previous.nestedCalls === next.nestedCalls
    && argumentsShallowEqual(previous.arguments, next.arguments)
}

// Streaming re-parses tool call arguments every frame, so the small argument objects are compared shallowly
function argumentsShallowEqual(a: Record<string, unknown>, b: Record<string, unknown>): boolean {
  if (a === b) return true
  const keysA = Object.keys(a)
  return keysA.length === Object.keys(b).length && keysA.every((key) => a[key] === b[key])
}

function lineCount(text: string): string {
  const count = text === "" ? 0 : text.replace(/\n$/, "").split("\n").length
  return `${count} ${count === 1 ? "line" : "lines"}`
}

function firstReadLine(call: ToolCall): number {
  const { offset } = call.arguments
  return typeof offset === "number" && offset > 0 ? offset : 1
}

const NESTED_CALL_LABELS: Record<NestedCallState, string> = { succeeded: "succeeded", failed: "failed", unfinished: "not finished" }

function NestedCallIndicator({ state }: { state: NestedCallState }) {
  switch (state) {
    case "succeeded": return <Check size={12} strokeWidth={2} />
    case "failed": return <CircleAlert size={12} strokeWidth={1.8} />
    case "unfinished": return <CircleSlash size={12} strokeWidth={1.8} className="pi-activity-row-idle" />
  }
}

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

function InputCode({ code }: { code: NonNullable<ToolCallRowProps["code"]> }) {
  return <div className="pi-tool-call-code"><CodeBlock codeString={code.text} language={code.language} theme={useThemeName()} /></div>
}

function ArgumentsInput({ call }: { call: ToolCall }) {
  const [isExpanded, setIsExpanded] = useState(false)
  const inputId = useId()
  return (
    <>
      <div className="pi-tool-call-command">
        <span className="pi-shell-prompt" aria-hidden>$</span>
        <code>{formatToolCommand(call)}</code>
        <button
          type="button"
          className="pi-tool-call-input-toggle"
          aria-expanded={isExpanded}
          aria-controls={inputId}
          onClick={() => setIsExpanded((value) => !value)}
        >
          {isExpanded ? "Collapse input" : "Show full input"}
        </button>
      </div>
      <div id={inputId} hidden={!isExpanded} className="pi-tool-call-input">
        {isExpanded && (Object.keys(call.arguments).length > 0 ? (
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
  )
}

export const ToolCallRow = memo(function ToolCallRow({ call, run, streaming = false, onOpenFile, display, stages, code }: ToolCallRowProps) {
  const isRunning = run?.running === true
  const isError = run?.isError === true
  const isDone = run !== undefined && !isRunning
  // Edits start open; a click on the header overrides that
  const [userToggled, setUserToggled] = useState<boolean | null>(null)

  const resultText = runResultText(run)
  // Images are not shown here but by the transcript, outside the fold
  const hasImages = run?.result?.content.some((block) => block.type === "image") ?? false
  const resultIsEmpty = resultText !== null && (resultText.trim() === "" || resultText.trim() === "(no output)")
  const category = getToolCategory(call.name)
  const isOpen = userToggled ?? category === "edit"

  const filePath = getToolFilePath(call)
  const command = category === "terminal" && typeof call.arguments.command === "string" ? call.arguments.command : null
  const resultDiff = isDone && !isError ? getResultDiff(run.result?.details) : null
  const changedFiles = useMemo(() => resultDiff === null ? null : parseToolDiff(resultDiff), [resultDiff])
  const stats = useMemo(() => changedFiles && diffStats(changedFiles), [changedFiles])
  const writtenText = changedFiles ? null : getWrittenText(call)
  const isEdit = category === "edit" && !changedFiles && writtenText === null
  const proposedEdit = useMemo(() => isOpen && isEdit ? editPreview(call.arguments) : null, [isOpen, isEdit, call.arguments])
  const showsChange = changedFiles !== null || writtenText !== null || proposedEdit !== null
  // A file call's path is in the header already; anything else it was given must stay readable
  const showsArguments = filePath === null || (isDone && !showsChange && Object.keys(call.arguments).length > 1)
  const exit = isError && category === "terminal" ? shellOutcome(resultText ?? "") : null
  const todoSummary = category === "todo" ? getTodoSummary(call.arguments) : null
  const preview = getToolPreview(call)
  const previewTarget = getPreviewTarget(call, onOpenFile !== undefined)

  const openPreviewTarget = () => {
    if (previewTarget?.kind === "file") onOpenFile?.(previewTarget.path)
    else if (previewTarget?.kind === "web") window.open(previewTarget.url, "_blank", "noopener,noreferrer")
  }

  return (
    <ToolRowFrame
      run={run}
      streaming={streaming}
      icon={display?.icon ?? CATEGORY_ICONS[category]}
      category={category}
      name={display?.label ?? getToolLabel(call.name)}
      preview={preview}
      onPreviewClick={previewTarget ? openPreviewTarget : undefined}
      stages={stages}
      open={isOpen}
      onOpenChange={setUserToggled}
      trailing={
        <>
          {stats && (
            <span className="pi-activity-row-outcome">
              {stats.added > 0 && <span data-tone="green">+{stats.added}</span>}
              {stats.removed > 0 && <span data-tone="red">−{stats.removed}</span>}
            </span>
          )}
          {writtenText !== null && !isError && (
            <span className="pi-activity-row-outcome">{!isDone && (isRunning || streaming) && "writing · "}{lineCount(writtenText)}</span>
          )}
          {exit && <span className="pi-activity-row-outcome" data-tone="red">{exit}</span>}
          <RowFigures run={run} />
        </>
      }
    >
      {code ? <InputCode code={code} /> : command !== null ? <ShellCommand command={command} /> : showsArguments && <ArgumentsInput call={call} />}
      {todoSummary && (
        <div className="pi-tool-call-todo-badge">
          <span className="pi-todo-op-tag" data-op={todoSummary.op}>{todoSummary.action}</span>
          <span className="pi-todo-task-name">{todoSummary.task ?? todoSummary.label}</span>
        </div>
      )}
      {changedFiles ? <DiffView files={changedFiles} path={filePath} />
        : writtenText !== null ? <FileTextView text={writtenText} path={filePath} keep={isDone ? "start" : "end"} />
        : proposedEdit && <DiffView key="proposed" files={proposedEdit} path={filePath} />}
      {isRunning && (resultText ?? "").trim() === "" ? (
        // No output yet: say so instead of "(no output)", which would claim the tool finished with nothing.
        !showsChange && <div className="pi-tool-call-running" data-tool-running="true">Running…</div>
      ) : run?.result && !(showsChange && !isError) && !(resultIsEmpty && hasImages) ? (
        <WholeOutput text={resultText ?? ""} shortened={run.result.shortened}>
          {(text) => category === "read" && filePath !== null && !isError && !resultIsEmpty
            ? <FileTextView text={text} path={filePath} firstLine={firstReadLine(call)} keep="start" />
            : <PairedResult text={text} isEmpty={resultIsEmpty} isError={isError && category !== "terminal"} keep={category === "search" ? "start" : "end"} />}
        </WholeOutput>
      ) : null}
      {call.nestedCalls && call.nestedCalls.length > 0 && <NestedCalls calls={call.nestedCalls} />}
    </ToolRowFrame>
  )
}, comparePropsBy<ToolCallRowProps>({
  call: isSameCall,
  run: Object.is,
  streaming: Object.is,
  onOpenFile: Object.is,
  display: (previous, next) => previous?.label === next?.label && previous?.icon === next?.icon,
  stages: Object.is,
  code: (previous, next) => previous?.text === next?.text && previous?.language === next?.language,
}))
