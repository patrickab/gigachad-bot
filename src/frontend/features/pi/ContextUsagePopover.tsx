// The top bar's context readout as a trigger, opening what a thread's context is made of (the parts of ./contextUsage).
// - Shows the window as a bar, then the prompt and conversation parts; the system prompt's skills, context files and tools unfold
//   below their rows. Tools unfold by origin (built-in, then one group per MCP server) once the breakdown lists an MCP server
// - Hovering a row or a bar segment singles it out in both
// - A count the harness estimated reads `~` (and "about" to a screen reader); a part or row the breakdown lacks is not shown
// - Tools the harness has not measured yet read "not measured" instead of an estimate from their names
// - Nothing here knows the harness: what shows depends only on the fields the breakdown carries
"use client"

import { ChevronRight } from "lucide-react"
import { useState, type CSSProperties, type ReactNode } from "react"
import { PillPopover, usePillPopover } from "@/components/ui/PillPopover"
import { cn, formatCount } from "@/lib/utils"
import {
  contextBar, contextParts, formatShare,
  type ContextBarSegment, type ContextBreakdown, type ContextDetail, type ContextPart, type ContextPartId,
} from "./contextUsage"

/** Muted, separable hues: cool for the prompt, warm for the conversation. `other` stays ink. A custom theme limits their lightness. */
const HUE: Partial<Record<ContextPartId, number>> = {
  system: 250, contextFiles: 285, tools: 200,
  conversation: 115, user: 150, assistant: 115, thinking: 80, toolCalls: 50, toolResults: 25,
}

export function partColor(id: ContextPartId): string {
  const hue = HUE[id]
  return hue === undefined ? "var(--ink-faint)" : `oklch(clamp(var(--code-min-quiet, 0), 0.66, var(--code-max-quiet, 1)) 0.11 ${hue})`
}

const BUFFER_FILL = "repeating-linear-gradient(135deg, var(--divider-strong) 0 2px, transparent 2px 5px)"
const NOT_MEASURED = "not measured"
type Highlight = ContextPartId | "free" | "buffer" | null

function segmentStyle(id: Exclude<Highlight, null>): CSSProperties {
  if (id === "free") return { backgroundColor: "var(--hover-overlay-strong)" }
  if (id === "buffer") return { backgroundImage: BUFFER_FILL }
  return { backgroundColor: partColor(id) }
}

/** `~1.2k` for an estimated count, `1.2k` for a measured one. */
function formatTokens({ tokens, estimated }: { tokens: number; estimated: boolean }): string {
  return `${estimated ? "~" : ""}${formatCount(tokens)}`
}

/** A row of segments as one rounded bar; hovering a segment singles it out. */
function SegmentBar({ segments, height, highlight, onHighlight }: {
  segments: ContextBarSegment[]
  height: string
  highlight: Highlight
  onHighlight: (id: Highlight) => void
}) {
  return (
    <div className={cn("flex w-full gap-px overflow-hidden rounded-full bg-hover", height)} onMouseLeave={() => onHighlight(null)}>
      {segments.filter((segment) => segment.share > 0).map((segment) => (
        <div
          key={segment.id}
          data-segment={segment.id}
          onMouseEnter={() => onHighlight(segment.id)}
          className={cn("h-full min-w-[2px] transition-opacity duration-150", highlight && highlight !== segment.id && "opacity-30")}
          style={{ width: `${segment.share * 100}%`, ...segmentStyle(segment.id) }}
        />
      ))}
    </div>
  )
}

/**
 * The window (used by part, free, buffer, the auto-compact mark), then the used part alone at full width: in a large window
 * the used share is a sliver, the second bar keeps its makeup readable.
 */
function Bars({ breakdown, highlight, onHighlight }: { breakdown: ContextBreakdown; highlight: Highlight; onHighlight: (id: Highlight) => void }) {
  const full = contextBar(breakdown)
  const makeup = contextBar({ ...breakdown, windowTokens: null })
  const caption = "text-[10px] leading-none text-ink-faint"
  return (
    <div aria-hidden="true" className="flex flex-col gap-1.5 px-1.5">
      {full.measured && <>
        <div className="relative flex justify-between">
          <span className={caption}>window</span>
          {full.compactAt !== null && <span className={caption}>auto-compact at {formatCount(Math.round(full.compactAt * breakdown.windowTokens!))}</span>}
        </div>
        <div className="relative">
          <SegmentBar segments={full.segments} height="h-1.5" highlight={highlight} onHighlight={onHighlight} />
          {full.compactAt !== null && <div className="absolute -inset-y-0.5 w-px bg-ink-muted" style={{ left: `${full.compactAt * 100}%` }} />}
        </div>
      </>}
      <span className={cn(caption, full.measured && "pt-1")}>{full.measured ? "used, by part" : "by part"}</span>
      <SegmentBar segments={makeup.segments} height="h-3" highlight={highlight} onHighlight={onHighlight} />
    </div>
  )
}

/** One part: swatch, label, its tokens and share; a meter of the share behind it. Unfolds its rows, or its tool groups. */
function PartRow({ part, total, highlight, onHighlight }: {
  part: ContextPart
  total: number
  highlight: Highlight
  onHighlight: (id: Highlight) => void
}) {
  const [open, setOpen] = useState(false)
  const groups = part.toolGroups ?? []
  const rowCount = groups.length > 0 ? groups.length : part.items.length
  const color = partColor(part.id)
  const dimmed = highlight !== null && highlight !== part.id
  const body: ReactNode = <>
    <span aria-hidden="true" className="absolute inset-y-0.5 left-0 rounded-sm opacity-20" style={{ width: `${(part.tokens / Math.max(total, 1)) * 100}%`, backgroundColor: color }} />
    <span aria-hidden="true" className="relative size-2 shrink-0 rounded-[3px]" style={{ backgroundColor: color }} />
    <span className="relative min-w-0 flex-1 truncate text-left text-ink-muted">{part.label}</span>
    {rowCount > 0 && <ChevronRight size={12} aria-hidden="true" className={cn("relative shrink-0 text-ink-faint transition-transform", open && "rotate-90")} />}
    <span className="relative w-24 shrink-0 text-right font-mono tabular-nums text-ink">{part.unmeasured ? NOT_MEASURED : formatTokens(part)}</span>
    <span className="relative w-9 shrink-0 text-right font-mono tabular-nums text-ink-faint">{!part.unmeasured && formatShare(part.tokens, total)}</span>
  </>
  const rowClass = cn("relative flex h-6 w-full items-center gap-2 rounded px-1.5 text-xs transition-opacity duration-150", dimmed && "opacity-40")
  const hover = { onMouseEnter: () => onHighlight(part.id), onMouseLeave: () => onHighlight(null) }
  const tokensLabel = part.unmeasured ? NOT_MEASURED : `${part.estimated ? "about " : ""}${part.tokens} tokens`
  return (
    <li>
      {rowCount > 0 ? (
        <button
          type="button"
          aria-expanded={open}
          aria-label={`${part.label}: ${tokensLabel}, ${rowCount} parts`}
          onClick={() => setOpen(!open)}
          className={cn(rowClass, "hover:bg-hover")}
          {...hover}
        >{body}</button>
      ) : <div className={rowClass} {...hover}>{body}</div>}
      {open && (
        <ul className="mb-1 ml-[1.15rem] border-l border-divider pl-2.5 pr-[3.125rem]">
          {groups.length > 0
            ? groups.map((group) => (
                <li key={group.server ?? ""}>
                  <div className="flex h-5 items-center gap-2 text-[10px] font-medium uppercase tracking-wider text-ink-faint">
                    <span className="min-w-0 flex-1 truncate">{group.server === null ? "Built-in" : `MCP · ${group.server}`}</span>
                    <span className="shrink-0 font-mono normal-case tracking-normal tabular-nums">{!part.unmeasured && `${formatTokens(group)} · ${formatShare(group.tokens, total)}`}</span>
                  </div>
                  <ul>{group.items.map((item) => <DetailLine key={item.name} detail={item} unmeasured={part.unmeasured} />)}</ul>
                </li>
              ))
            : part.items.map((item) => <DetailLine key={item.name} detail={item} unmeasured={part.unmeasured} />)}
        </ul>
      )}
    </li>
  )
}

/** One row of a part: its name (a skill, a file's path, a tool) and tokens. */
function DetailLine({ detail, unmeasured }: { detail: ContextDetail; unmeasured?: boolean }) {
  return (
    <li className="flex h-5 items-center gap-2 text-[11px]">
      <span className="min-w-0 flex-1 truncate text-left font-mono text-ink-subtle" title={detail.name}>{detail.name}</span>
      <span className="shrink-0 font-mono tabular-nums text-ink-muted">{!unmeasured && formatTokens(detail)}</span>
    </li>
  )
}

function Group({ title, right, children }: { title: string; right: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-0.5">
      <div className="flex items-baseline justify-between px-1.5 pb-0.5 text-[10px] font-medium uppercase tracking-wider text-ink-faint">
        <span>{title}</span>
        <span className="font-mono normal-case tracking-normal tabular-nums">{right}</span>
      </div>
      <ul className="flex flex-col">{children}</ul>
    </section>
  )
}

function WindowRow({ id, label, tokens, windowTokens, highlight, onHighlight }: {
  id: "free" | "buffer"
  label: string
  tokens: number
  windowTokens: number
  highlight: Highlight
  onHighlight: (id: Highlight) => void
}) {
  return (
    <li
      onMouseEnter={() => onHighlight(id)}
      onMouseLeave={() => onHighlight(null)}
      className={cn("flex h-6 items-center gap-2 px-1.5 text-xs transition-opacity duration-150", highlight !== null && highlight !== id && "opacity-40")}
    >
      <span aria-hidden="true" className="size-2 shrink-0 rounded-[3px] ring-1 ring-inset ring-divider-strong" style={segmentStyle(id)} />
      <span className="min-w-0 flex-1 truncate text-ink-muted">{label}</span>
      <span className="w-24 shrink-0 text-right font-mono tabular-nums text-ink">{formatCount(tokens)} <span className="text-ink-faint">tok</span></span>
      <span className="w-9 shrink-0 text-right font-mono tabular-nums text-ink-faint">{formatShare(tokens, windowTokens)}</span>
    </li>
  )
}

/** The panel's content: header, window bar, the prompt and conversation parts, free space and buffer. */
export function ContextBreakdownView({ breakdown }: { breakdown: ContextBreakdown }) {
  const [highlight, setHighlight] = useState<Highlight>(null)
  const { usedTokens, windowTokens } = breakdown
  const reserveTokens = breakdown.compactionReserveTokens ?? null
  const shown = contextParts(breakdown).filter((part) => part.tokens > 0)
  const group = (name: ContextPart["group"]) => shown.filter((part) => part.group === name)
  const sum = (parts: ContextPart[]) => parts.reduce((total, part) => total + part.tokens, 0)
  const totalTokens = sum(shown)
  const buffer = windowTokens && reserveTokens !== null ? Math.min(reserveTokens, windowTokens) : 0
  const free = windowTokens ? Math.max(windowTokens - usedTokens - buffer, 0) : 0
  const rows = (parts: ContextPart[]) => parts.map((part) => (
    <PartRow key={part.id} part={part} total={totalTokens} highlight={highlight} onHighlight={setHighlight} />
  ))
  const groupLabel = (parts: ContextPart[]) => `${formatCount(sum(parts))} tok · ${formatShare(sum(parts), totalTokens)}`

  return (
    <div className="flex flex-col gap-3 p-3">
      <header className="flex flex-col px-1.5">
        <span className="font-mono text-lg leading-tight tabular-nums text-ink">
          {windowTokens ? `${((usedTokens / windowTokens) * 100).toFixed(1)}%` : formatCount(usedTokens)}
        </span>
        <span className="text-xs text-ink-muted">
          {windowTokens ? `${formatCount(usedTokens)} of ${formatCount(windowTokens)} tokens` : "tokens, window unknown"}
        </span>
      </header>
      <Bars breakdown={breakdown} highlight={highlight} onHighlight={setHighlight} />
      {group("prompt").length > 0 && <Group title="Prompt" right={groupLabel(group("prompt"))}>{rows(group("prompt"))}</Group>}
      {group("conversation").length > 0 && <Group title="Conversation" right={groupLabel(group("conversation"))}>{rows(group("conversation"))}</Group>}
      {!!windowTokens && (
        <Group title="Window" right={`${formatCount(windowTokens)} tok`}>
          <WindowRow id="free" label="Free space" tokens={free} windowTokens={windowTokens} highlight={highlight} onHighlight={setHighlight} />
          {reserveTokens !== null && <WindowRow id="buffer" label="Compaction buffer" tokens={buffer} windowTokens={windowTokens} highlight={highlight} onHighlight={setHighlight} />}
        </Group>
      )}
    </div>
  )
}

/** The harness's own session id, what its CLI resumes by; a click selects it whole for copying. */
function SessionIdLine({ id }: { id: string }) {
  return (
    <div className="flex items-baseline gap-2 border-t border-divider px-4.5 py-2 text-[11px]">
      <span className="shrink-0 text-ink-faint">Session</span>
      <span className="min-w-0 flex-1 select-all break-all text-right font-mono text-ink-subtle">{id}</span>
    </div>
  )
}

/** `triggerContent` (the readout) as a button opening the breakdown below it, lined up with its right edge. */
export function ContextUsagePopover({ breakdown, harnessSessionId, triggerContent, triggerLabel, triggerClassName }: {
  breakdown: ContextBreakdown
  harnessSessionId?: string | null
  triggerContent: ReactNode
  triggerLabel: string
  triggerClassName?: string
}) {
  const popover = usePillPopover()
  return (
    <PillPopover
      popover={popover}
      triggerLabel={triggerLabel}
      triggerContent={triggerContent}
      triggerClassName={cn("h-6 px-1.5 font-mono tabular-nums", triggerClassName)}
      label="Context breakdown"
      placement="below"
      align="end"
      portal="trigger"
      panelClassName="w-[30rem] max-w-[95vw] max-h-[min(80vh,44rem)] overflow-y-auto"
    >
      <ContextBreakdownView breakdown={breakdown} />
      {harnessSessionId && <SessionIdLine id={harnessSessionId} />}
    </PillPopover>
  )
}
