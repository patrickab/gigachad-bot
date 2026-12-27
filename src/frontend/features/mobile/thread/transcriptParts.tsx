// The phone's transcript building blocks (contract mobile-ui): messages as markdown, folded reasoning, one-line tool calls
// that open their input and output on tap, and the rendering of one agent-thread item.
// - Shape-neutral parts (`UserMessage`, `AssistantMessage`, `ReasoningBlock`, `ToolCallRow`) take plain values, so the chat
//   session view renders its own messages with them; only `TranscriptItemView` knows the thread's `ThreadItem`
// - Desktop renderer registrations (`features/threads/renderers`) are not consulted: their renderers live in desktop features
// - An injected context (e.g. an ended background process) is one fold row worded as on the desktop (`injectedContextLabel`),
//   opening to the process's output or the injected text; an ended process without a paired output part does not open
// - The factory's notices are the exception: worded by `factoryNoticesLabel`, opening to each notice's title, facts and text;
//   a merged wave's summary stands below the row without a tap
// - A tool call's nested calls (contract codemode-calls) list inside its one row, below its output, indented by depth as on the desktop; a codemode call shows
//   its script as its input
// - A run of tool calls and thoughts is one row (`StepGroup`): how many, how many failed, and the step under way
// - Images a tool call returned never hide: they stand below its row, or below the closed or open row of its steps
// - Touch targets are at least 44 px (`min-h-11`); every fold opens on tap, nothing waits on hover
"use client"

import Link from "next/link"
import { createContext, memo, use, useState, type ReactNode } from "react"
import { ArrowDownToLine, ChevronRight, Factory, Loader2, TerminalSquare } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import "@/components/content/markdown/MarkdownRenderer"
import { WholeOutput } from "@/components/content/WholeOutput"
import { FactoryNoticeBody, WaveSummaries } from "@/features/pi/FactoryNoticeRows"
import { ThreadPlot } from "@/features/pi/ThreadPlot"
import type { Json, NestedToolCall, ThreadImage, ThreadItem } from "@/lib/client"
import { factoryNoticesLabel, factoryNoticesOf } from "@/lib/domain/factoryNotices"
import {
  codemodeScriptOf, injectedContextLabel, poolMessageOf, nestedCallDepths, nestedCallState, SHELL_UI_PART_TOOL, shellRunOf, WIDGET_ERROR_UI_PART_TOOL, WIDGET_UI_PART_TOOL, filePreviewOf, PLOT_UI_PART_TOOL, plotTitleOf, PREVIEW_UI_PART_TOOL, widgetErrorOf, widgetOf, type NestedCallState, type ShortenedOutput,
} from "@/lib/domain/threads"
import { cn, isRecord } from "@/lib/utils"
import { threadHref } from "../routes"
import { ShownCard } from "./shown"
import { harnessText, type StepItem } from "./transcriptRows"

/** Argument keys that name what a tool call works on, in order of preference, for its one-line preview. */
const PREVIEW_KEYS = ["command", "path", "file_path", "filePath", "pattern", "query", "url", "description"]

const PRE_CLASS = "max-h-72 overflow-auto whitespace-pre-wrap break-words rounded-md bg-hover px-2 py-1.5 font-mono text-xs text-ink-subtle"

function ImageStrip({ images }: { images: readonly ThreadImage[] }) {
  if (images.length === 0) return null
  return (
    <div className="flex flex-wrap gap-2">
      {images.map((image) => (
        <a key={image.url} href={image.url} target="_blank" rel="noreferrer" className="block">
          {/* eslint-disable-next-line @next/next/no-img-element -- thread images are backend URLs, not static assets */}
          <img src={image.thumbUrl ?? image.url} alt="" className="max-h-48 max-w-full rounded-md border border-divider object-contain" />
        </a>
      ))}
    </div>
  )
}

/** The user's message: a right-aligned bubble with its markdown, attached images and context labels. */
export function UserMessage({ text, images = [], contextLabels = [] }: { text: string; images?: readonly ThreadImage[]; contextLabels?: readonly string[] }) {
  return (
    <div className="ml-8 flex flex-col items-end gap-1.5">
      {contextLabels.length > 0 && (
        <div className="flex flex-wrap justify-end gap-1">
          {contextLabels.map((label) => <span key={label} className="rounded-full border border-divider px-2 py-0.5 text-xs text-ink-subtle">{label}</span>)}
        </div>
      )}
      <ImageStrip images={images} />
      {text && (
        <div className="min-w-0 max-w-full rounded-2xl bg-surface-elevated px-3 py-2 text-sm">
          <LaTeXMarkdown content={text} compact />
        </div>
      )}
    </div>
  )
}

/** The agent's reply as markdown; `streaming` while it is still being written. */
export function AssistantMessage({ text, streaming = false }: { text: string; streaming?: boolean }) {
  return (
    <div className="min-w-0 text-sm">
      <LaTeXMarkdown content={text} streaming={streaming} compact />
    </div>
  )
}

/** A fold row: the whole row toggles `children` below it. */
function FoldRow({ label, detail, tone = "quiet", icon, children }: {
  label: string
  detail?: string
  tone?: "quiet" | "error"
  icon?: ReactNode
  children: ReactNode
}) {
  const [isOpen, setIsOpen] = useState(false)
  return (
    <div className="min-w-0">
      <button
        type="button"
        aria-expanded={isOpen}
        onClick={() => setIsOpen((open) => !open)}
        className={cn(
          "flex min-h-11 w-full min-w-0 items-center gap-2 rounded-md text-left text-xs active:bg-hover",
          tone === "error" ? "text-danger" : "text-ink-muted",
        )}
      >
        <ChevronRight className={cn("h-4 w-4 shrink-0 transition-transform", isOpen && "rotate-90")} aria-hidden="true" />
        {icon}
        <span className={cn("font-medium", detail ? "shrink-0" : "min-w-0 truncate")}>{label}</span>
        {detail && <span className="min-w-0 flex-1 truncate font-mono text-ink-faint">{detail}</span>}
      </button>
      {isOpen && <div className="flex flex-col gap-2 pb-2 pl-6">{children}</div>}
    </div>
  )
}

/** Reasoning, folded to one "Thinking" row. */
export function ReasoningBlock({ text }: { text: string }) {
  return (
    <FoldRow label="Thinking">
      <div className="text-xs text-ink-subtle"><LaTeXMarkdown content={text} compact /></div>
    </FoldRow>
  )
}

export interface ToolCallRowProps {
  name: string
  /** The call's arguments, shown pretty-printed when opened; their most telling value previews the row. */
  input: Json
  /** Absent until the tool answered. */
  output?: string
  /** Set when `output` is shortened: the whole one is read once the row opens. */
  shortened?: ShortenedOutput
  isError?: boolean
  /** No answer yet and the turn still runs. */
  isRunning?: boolean
  images?: readonly ThreadImage[]
  /** The calls the tool made while it ran, in start order. */
  nestedCalls?: readonly NestedToolCall[]
}

/** What a tool call's arguments are about, in one line: its command or path, else its first text argument. */
export function argumentPreview(input: Json): string {
  if (typeof input === "string") return input
  if (!isRecord(input)) return ""
  const preferredKey = PREVIEW_KEYS.find((key) => typeof input[key] === "string")
  const previewValue = preferredKey ? input[preferredKey] : Object.values(input).find((value) => typeof value === "string")
  return typeof previewValue === "string" ? previewValue.split("\n")[0] : ""
}

function formattedInput(input: Json): string {
  return typeof input === "string" ? input : JSON.stringify(input, null, 2)
}

const NESTED_CALL_LABELS: Record<NestedCallState, string> = { succeeded: "succeeded", failed: "failed", unfinished: "not finished" }

const NESTED_CALL_INDENT_PX = 12

/** The calls a tool made, indented by depth: each one's tool, how it ended, its arguments when kept and a failure's error text. */
function NestedCallList({ calls }: { calls: readonly NestedToolCall[] }) {
  const depths = nestedCallDepths(calls)
  return (
    <section aria-label="Calls" className="flex flex-col gap-1.5 text-xs">
      <span className="text-ink-subtle">Calls · {calls.length}</span>
      <ol className="flex flex-col gap-1.5">
        {calls.map((call) => {
          const state = nestedCallState(call)
          return (
            <li key={call.callId} data-nested-call={call.callId} className="flex min-w-0 flex-col gap-0.5" style={{ paddingLeft: `${depths.get(call.callId)! * NESTED_CALL_INDENT_PX}px` }}>
              <div className="flex min-w-0 items-baseline gap-2">
                <span className={cn("shrink-0 font-medium", state === "failed" ? "text-danger" : "text-ink-muted")}>{call.toolName}</span>
                <span className="shrink-0 text-ink-faint">{NESTED_CALL_LABELS[state]}</span>
                <span className="line-clamp-3 min-w-0 flex-1 break-all font-mono text-ink-faint">{call.args === null ? "arguments not kept" : JSON.stringify(call.args)}</span>
              </div>
              {state === "failed" && call.result!.content && <pre className={cn(PRE_CLASS, "text-danger")}>{call.result!.content}</pre>}
            </li>
          )
        })}
      </ol>
    </section>
  )
}

/** One tool call as a single row; a tap opens its input (a codemode call's script), output and the calls it made. */
export function ToolCallRow({ name, input, output, shortened, isError = false, isRunning = false, images = [], nestedCalls = [] }: ToolCallRowProps) {
  const icon = isRunning ? <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" aria-label="Running" /> : null
  const script = codemodeScriptOf(name, input)
  const row = (
    <FoldRow label={name} detail={argumentPreview(input)} tone={isError ? "error" : "quiet"} icon={icon}>
      <section aria-label={script === null ? "Input" : "Script"}><pre className={PRE_CLASS}>{script ?? formattedInput(input)}</pre></section>
      {output !== undefined && (
        <section aria-label="Output" className="flex flex-col gap-2">
          <WholeOutput text={output} shortened={shortened}>
            {(text) => <pre className={cn(PRE_CLASS, isError && "text-danger")}>{text || "(no output)"}</pre>}
          </WholeOutput>
        </section>
      )}
      {nestedCalls.length > 0 && <NestedCallList calls={nestedCalls} />}
    </FoldRow>
  )
  return images.length === 0 ? row : <div className="flex flex-col gap-2">{row}<ImageStrip images={images} /></div>
}

type UiPartItem = Extract<ThreadItem, { kind: "uiPart" }>

/** A displayed Pi `custom/*` message as markdown; every other harness item stays out of the phone transcript. */
function HarnessItemView({ item }: { item: Extract<ThreadItem, { kind: "harness" }> }) {
  const text = harnessText(item)
  if (!text) return null
  return <div className="text-sm text-ink-muted"><LaTeXMarkdown content={text} compact /></div>
}

/** The thread whose items are drawn: a plot's figure is read from it. */
export const TranscriptThreadContext = createContext<string | null>(null)

/** A UI-only part: a `!` shell run as its command and output, a plot as its figure, any other part as its content's text. */
function UiPartView({ part }: { part: UiPartItem }) {
  const threadId = use(TranscriptThreadContext)
  const { content } = part
  const shellRun = part.tool === SHELL_UI_PART_TOOL ? shellRunOf(content) : null
  if (shellRun) {
    return (
      <div className="flex flex-col gap-1 font-mono text-xs">
        <div className="flex items-center gap-1.5 text-ink-muted"><TerminalSquare className="h-3.5 w-3.5" aria-hidden="true" />$ {shellRun.command}</div>
        {shellRun.output && <pre className={PRE_CLASS}>{shellRun.output}</pre>}
      </div>
    )
  }
  const widget = part.tool === WIDGET_UI_PART_TOOL ? widgetOf(content) : null
  if (widget) return <ShownCard kind="widget" id={widget.widget} title={widget.title} />
  const preview = part.tool === PREVIEW_UI_PART_TOOL ? filePreviewOf(content) : null
  if (preview) return <ShownCard kind="file" id={preview.file} title={preview.title} />
  const plotTitle = part.tool === PLOT_UI_PART_TOOL ? plotTitleOf(content) : null
  if (plotTitle && threadId) return <ThreadPlot threadId={threadId} callId={part.callId} title={plotTitle} />
  const widgetError = part.tool === WIDGET_ERROR_UI_PART_TOOL ? widgetErrorOf(content) : null
  if (widgetError) return <p className="text-xs text-ink-muted">Script error in {widgetError.title}: {widgetError.message}</p>
  const text = typeof content === "string" ? content : JSON.stringify(content, null, 2)
  return <pre className={PRE_CLASS}>{text}</pre>
}

/** An injected context as one row: an ended process opens to its output (not without one), any other injection to its text. */
function InjectedContextView({ item }: { item: Extract<ThreadItem, { kind: "contextInjected" }> }) {
  const notices = factoryNoticesOf(item)
  if (notices) {
    return (
      <>
        <FoldRow label={factoryNoticesLabel(notices)} icon={<Factory className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />}>
          {notices.map((notice, index) => (
            <div key={index}>
              <p className="break-words text-xs text-ink">{notice.title}</p>
              <FactoryNoticeBody notice={notice} />
            </div>
          ))}
        </FoldRow>
        <WaveSummaries notices={notices} />
      </>
    )
  }
  const isProcess = item.source.kind === "process"
  const label = injectedContextLabel(item)
  const iconClass = "h-3.5 w-3.5 shrink-0"
  const icon = isProcess ? <TerminalSquare className={iconClass} aria-hidden="true" /> : <ArrowDownToLine className={iconClass} aria-hidden="true" />
  const text = isProcess ? item.processExit && (item.processExit.output || "(no output)") : item.text
  if (!text) {
    return <div className="flex min-h-11 min-w-0 items-center gap-2 pl-6 text-xs text-ink-muted">{icon}<span className="truncate font-medium">{label}</span></div>
  }
  const message = poolMessageOf(item)
  return (
    <FoldRow label={label} icon={icon}>
      {message ? <LaTeXMarkdown content={message.markdown} /> : <pre className={PRE_CLASS}>{text}</pre>}
    </FoldRow>
  )
}

export const NOTICE_TONE = { info: "text-ink-subtle", warning: "text-ink-muted", error: "text-danger" } as const

/** One thread item at phone width; `isThreadRunning` marks a tool call without answer as running. */
export const TranscriptItemView = memo(function TranscriptItemView({ item, isStreaming = false, isThreadRunning = false, hidesImages = false }: {
  item: ThreadItem
  isStreaming?: boolean
  isThreadRunning?: boolean
  /** The images of a tool call are shown by the row around it. */
  hidesImages?: boolean
}) {
  switch (item.kind) {
    case "user":
      return <UserMessage text={item.text} images={item.images} contextLabels={item.contextLabels} />
    case "assistant":
      return <AssistantMessage text={item.text} streaming={isStreaming} />
    case "reasoning":
      return <ReasoningBlock text={item.text} />
    case "toolCall":
      return (
        <ToolCallRow
          name={item.toolName}
          input={item.args}
          output={item.result?.content}
          shortened={item.result?.shortened}
          isError={item.result?.isError}
          isRunning={!item.result && isThreadRunning}
          images={hidesImages ? [] : item.result?.images}
          nestedCalls={item.nestedCalls}
        />
      )
    case "subagent":
      return (
        <div className="flex min-h-11 items-center gap-2 text-xs text-ink-muted">
          <span className="font-medium">Subagent</span>
          {item.childThreadId
            ? <Link href={threadHref(item.childThreadId)} className="min-w-0 flex-1 truncate underline">{item.label}</Link>
            : <span className="min-w-0 flex-1 truncate">{item.label}</span>}
          {item.status && <span className="shrink-0 text-ink-faint">{item.status}</span>}
        </div>
      )
    case "notice":
      return <p className={cn("text-xs", NOTICE_TONE[item.level])}>{item.text}</p>
    case "harness":
      return <HarnessItemView item={item} />
    case "uiPart":
      return <UiPartView part={item} />
    case "contextInjected":
      return <InjectedContextView item={item} />
  }
})

function hasSameSteps(left: StepGroupProps, right: StepGroupProps): boolean {
  return left.isLatest === right.isLatest && left.isThreadRunning === right.isThreadRunning
    && left.steps.length === right.steps.length && left.steps.every((step, index) => step === right.steps[index])
}

interface StepGroupProps {
  steps: readonly StepItem[]
  isThreadRunning: boolean
  /** The run still adds to these steps: the newest one is named. */
  isLatest: boolean
}

/** Consecutive tool calls and thoughts as one row; a single one shows as itself. */
export const StepGroup = memo(function StepGroup({ steps, isThreadRunning, isLatest }: StepGroupProps) {
  if (steps.length === 1) return <TranscriptItemView item={steps[0]} isThreadRunning={isThreadRunning} />
  const calls = steps.filter((step) => step.kind === "toolCall")
  const failedCount = calls.filter((call) => call.result?.isError).length
  const newest = steps[steps.length - 1]
  const toolNames = [...new Set(calls.map((call) => call.toolName))].join(", ")
  const detail = !isLatest ? toolNames : newest.kind === "toolCall" ? `${newest.toolName} ${argumentPreview(newest.args)}` : "Thinking"
  const images = calls.flatMap((call) => call.result?.images ?? [])
  const row = (
    <FoldRow
      label={failedCount > 0 ? `${steps.length} steps, ${failedCount} failed` : `${steps.length} steps`}
      detail={detail}
      icon={isLatest ? <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin motion-reduce:animate-none" aria-label="Running" /> : null}
    >
      <div className="-ml-4 flex flex-col">
        {steps.map((step) => <TranscriptItemView key={step.itemId} item={step} isThreadRunning={isThreadRunning} hidesImages />)}
      </div>
    </FoldRow>
  )
  return images.length === 0 ? row : <div className="flex flex-col gap-2">{row}<ImageStrip images={images} /></div>
}, hasSameSteps)
