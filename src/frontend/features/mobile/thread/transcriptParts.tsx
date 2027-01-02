// The phone's transcript parts: messages as markdown, and reasoning, tool calls and injected context as rows that open on
// tap. Images a tool call returned always show.
"use client"

import { createContext, memo, use, useState, type ReactElement, type ReactNode } from "react"
import { ArrowDownToLine, ChevronRight, Factory, FoldVertical, LibraryBig, Loader2, Scissors, Sparkles, TerminalSquare } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import "@/components/content/markdown/MarkdownRenderer"
import { WholeOutput } from "@/components/content/WholeOutput"
import { FactoryNoticeBody, WaveSummaries } from "@/features/threads/FactoryNoticeRows"
import { ThreadPlot } from "@/features/threads/ThreadPlot"
import { splitPrompt, type SkillBlock } from "@/features/threads/skillText"
import type { Json, NestedToolCall, ThreadImage, ThreadItem } from "@/lib/client"
import { factoryNoticesLabel, factoryNoticesOf } from "@/lib/domain/factoryNotices"
import {
  codemodeScriptOf, injectedContextLabel, poolMessageOf, nestedCallDepths, nestedCallState, SHELL_UI_PART_TOOL, shellRunOf, WIDGET_ERROR_UI_PART_TOOL, WIDGET_UI_PART_TOOL, filePreviewOf, PLOT_UI_PART_TOOL, plotTitleOf, PREVIEW_UI_PART_TOOL, widgetErrorOf, widgetOf, writtenNoteOf, ZETTELKASTEN_UI_PART_TOOL, type NestedCallState, type ShortenedOutput,
} from "@/lib/domain/threads"
import { cn, formatCount, isRecord } from "@/lib/utils"
import { ShownCard } from "./shown"
import { harnessText, type StepItem } from "./transcriptRows"

/** In order of preference. */
const PREVIEW_KEYS = ["command", "path", "file_path", "filePath", "pattern", "query", "url", "description"]

const PRE_CLASS = "max-h-72 overflow-auto whitespace-pre-wrap break-words rounded-md bg-hover px-2 py-1.5 font-mono text-xs text-ink-subtle"

/** Opens a transcript image in full screen. */
export const OpenImageContext = createContext<((url: string) => void) | null>(null)

function ImageStrip({ images }: { images: readonly ThreadImage[] }) {
  const open = use(OpenImageContext)
  if (images.length === 0) return null
  return (
    <div className="flex flex-wrap gap-2">
      {images.map((image) => (
        <button key={image.url} type="button" aria-label="Open image" onClick={() => open?.(image.url)} className="block">
          {/* eslint-disable-next-line @next/next/no-img-element -- thread images are backend URLs, not static assets */}
          <img src={image.thumbUrl ?? image.url} alt="" className="max-h-48 max-w-full rounded-md border border-divider object-contain" />
        </button>
      ))}
    </div>
  )
}

export function UserMessage({ text, skill, images = [], contextLabels = [] }: {
  text: string
  /** The skill the message called. */
  skill?: SkillBlock
  images?: readonly ThreadImage[]
  contextLabels?: readonly string[]
}) {
  return (
    <div className="ml-8 flex flex-col items-end gap-1.5">
      {skill && (
        <div className="max-w-full">
          <FoldRow label={`Skill · ${skill.name}`} icon={<Sparkles className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />}>
            <div className="text-xs text-ink-subtle"><LaTeXMarkdown content={skill.body} compact /></div>
          </FoldRow>
        </div>
      )}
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

export function AssistantMessage({ text, streaming = false }: { text: string; streaming?: boolean }) {
  return (
    <div className="min-w-0 text-sm">
      <LaTeXMarkdown content={text} streaming={streaming} compact />
    </div>
  )
}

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

export function ReasoningBlock({ text }: { text: string }) {
  return (
    <FoldRow label="Thinking">
      <div className="text-xs text-ink-subtle"><LaTeXMarkdown content={text} compact /></div>
    </FoldRow>
  )
}

export interface ToolCallRowProps {
  name: string
  input: Json
  /** The answer, or what the running tool printed so far; absent before either. */
  output?: string
  /** Set when `output` is shortened. */
  shortened?: ShortenedOutput
  isError?: boolean
  /** No answer yet and the turn still runs. */
  isRunning?: boolean
  images?: readonly ThreadImage[]
  /** In start order. */
  nestedCalls?: readonly NestedToolCall[]
}

/** One line of what a tool call works on: its command or path, else its first text argument. */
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

function HarnessItemView({ item }: { item: Extract<ThreadItem, { kind: "harness" }> }) {
  const text = harnessText(item)
  if (!text) return null
  return <div className="text-sm text-ink-muted"><LaTeXMarkdown content={text} compact /></div>
}

/** A saved zettelkasten note; the phone has no page to open it on. */
function NoteCard({ title, summary }: { title: string; summary: string }) {
  return (
    <div className="flex flex-col gap-1 rounded-2xl border border-divider bg-surface px-3.5 py-2">
      <span className="break-words text-sm text-ink">{title}</span>
      {summary && <span className="break-words text-xs text-ink-subtle">{summary}</span>}
      <span className="flex items-center gap-1.5 text-xs text-ink-faint"><LibraryBig className="h-3.5 w-3.5" aria-hidden="true" />Zettelkasten</span>
    </div>
  )
}

/** The id of the thread whose items are drawn, to read a plot's figure from. */
export const TranscriptThreadContext = createContext<string | null>(null)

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
  const note = part.tool === ZETTELKASTEN_UI_PART_TOOL ? writtenNoteOf(content) : null
  if (note) return <NoteCard title={note.title} summary={note.summary} />
  const widgetError = part.tool === WIDGET_ERROR_UI_PART_TOOL ? widgetErrorOf(content) : null
  if (widgetError) return <p className="text-xs text-ink-muted">Script error in {widgetError.title}: {widgetError.message}</p>
  const text = typeof content === "string" ? content : JSON.stringify(content, null, 2)
  return <pre className={PRE_CLASS}>{text}</pre>
}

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

function ShortenedContextView({ item }: { item: Extract<ThreadItem, { kind: "contextPruned" | "contextFolded" }> }) {
  const isPruned = item.kind === "contextPruned"
  const Icon = isPruned ? Scissors : FoldVertical
  const subject = isPruned ? `${item.callIds.length} tool call${item.callIds.length === 1 ? "" : "s"}` : item.title
  const freed = item.freedTokens === null ? "" : `${formatCount(item.freedTokens)} tokens freed`
  const ledger = isPruned ? [] : item.ledger ?? []
  return (
    <FoldRow
      label={isPruned ? "Pruned context" : "Folded context"}
      detail={[subject, freed].filter(Boolean).join(" · ")}
      icon={<Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />}
    >
      <div className="text-xs text-ink-subtle">
        <LaTeXMarkdown content={item.summary} compact />
        {ledger.length > 0 && <ul className="mt-1 list-disc pl-4">{ledger.map((entry, index) => <li key={index}>{entry}</li>)}</ul>}
      </div>
    </FoldRow>
  )
}

export const NOTICE_TONE = { info: "text-ink-subtle", warning: "text-ink-muted", error: "text-danger" } as const

// Returns `ReactElement`, not `ReactNode`, which allows undefined: so the type check reports an item kind without a case
export const TranscriptItemView = memo(function TranscriptItemView({ item, isStreaming = false, isThreadRunning = false, hidesImages = false }: {
  item: ThreadItem
  isStreaming?: boolean
  isThreadRunning?: boolean
  /** The images of a tool call are shown by the row around it. */
  hidesImages?: boolean
}): ReactElement {
  switch (item.kind) {
    case "user":
      return <UserMessage {...splitPrompt(item.text)} images={item.images} contextLabels={item.contextLabels} />
    case "assistant":
      return <AssistantMessage text={item.text} streaming={isStreaming} />
    case "reasoning":
      return <ReasoningBlock text={item.text} />
    case "toolCall":
      return (
        <ToolCallRow
          name={item.toolName}
          input={item.args}
          output={item.result ? item.result.content : (isThreadRunning && item.liveOutput) || undefined}
          shortened={item.result?.shortened}
          isError={item.result?.isError}
          isRunning={!item.result && isThreadRunning}
          images={hidesImages ? [] : item.result?.images}
          nestedCalls={item.nestedCalls}
        />
      )
    case "notice":
      return <p className={cn("text-xs", NOTICE_TONE[item.level])}>{item.text}</p>
    case "harness":
      return <HarnessItemView item={item} />
    case "uiPart":
      return <UiPartView part={item} />
    case "contextInjected":
      return <InjectedContextView item={item} />
    case "contextPruned":
    case "contextFolded":
      return <ShortenedContextView item={item} />
  }
})

function hasSameSteps(left: StepGroupProps, right: StepGroupProps): boolean {
  return left.isLatest === right.isLatest && left.isThreadRunning === right.isThreadRunning
    && left.steps.length === right.steps.length && left.steps.every((step, index) => step === right.steps[index])
}

interface StepGroupProps {
  steps: readonly StepItem[]
  isThreadRunning: boolean
  /** The running turn still adds to these steps. */
  isLatest: boolean
}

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
