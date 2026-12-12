"use client"

import { ChevronRight } from "lucide-react"
import { useState, type CSSProperties, type ReactNode } from "react"
import { PillPopover, usePillPopover } from "@/components/ui/PillPopover"
import { cn } from "@/lib/utils"
import { contextBar, formatCount, formatShare, type ContextBarSegment, type ContextBreakdown, type ContextCategory, type ContextCategoryId } from "./contextUsage"

/**
 * The context readout as a trigger, opening what the session's context is made of (`contextUsage.ts`): the window as a bar (parts, free
 * space, compaction buffer with the auto-compact mark), then the prompt and conversation parts with their exact characters, the system
 * prompt sections, context files and tools unfolding below their rows. Hovering a row or a segment singles it out in both.
 */

/** Muted, separable hues: cool for the prompt, warm for the conversation. `other` stays ink. */
const HUE: Partial<Record<ContextCategoryId, number>> = {
  system: 250, contextFiles: 285, skills: 320, tools: 200,
  user: 150, assistant: 115, thinking: 80, toolCalls: 50, toolResults: 25, summaries: 350,
}

export function categoryColor(id: ContextCategoryId): string {
  const hue = HUE[id]
  return hue === undefined ? "var(--ink-faint)" : `oklch(66% 0.11 ${hue})`
}

const BUFFER_FILL = "repeating-linear-gradient(135deg, var(--divider-strong) 0 2px, transparent 2px 5px)"
/** Unfolded rows list this many items, the rest as a count. */
const MAX_ITEMS = 8
type Highlight = ContextCategoryId | "free" | "buffer" | null

function segmentStyle(id: Exclude<Highlight, null>): CSSProperties {
  if (id === "free") return { backgroundColor: "var(--hover-overlay-strong)" }
  if (id === "buffer") return { backgroundImage: BUFFER_FILL }
  return { backgroundColor: categoryColor(id) }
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
 * The window (used by part, free, buffer, the auto-compact mark), then the used part alone at full width by characters: in a large window
 * the used share is a sliver, the second bar keeps its makeup readable.
 */
function Bars({ breakdown, highlight, onHighlight }: { breakdown: ContextBreakdown; highlight: Highlight; onHighlight: (id: Highlight) => void }) {
  const full = contextBar(breakdown)
  const makeup = contextBar({ ...breakdown, usedTokens: null })
  const caption = "text-[10px] leading-none text-ink-faint"
  return (
    <div aria-hidden="true" className="flex flex-col gap-1.5 px-1.5">
      {full.measured && <>
        <div className="relative flex justify-between">
          <span className={caption}>window</span>
          {full.compactAt !== null && <span className={caption}>auto-compact at {formatCount(Math.round(full.compactAt * breakdown.contextWindow!))}</span>}
        </div>
        <div className="relative">
          <SegmentBar segments={full.segments} height="h-1.5" highlight={highlight} onHighlight={onHighlight} />
          {full.compactAt !== null && <div className="absolute -inset-y-0.5 w-px bg-ink-muted" style={{ left: `${full.compactAt * 100}%` }} />}
        </div>
      </>}
      <span className={cn(caption, full.measured && "pt-1")}>{full.measured ? "used, by characters" : "by characters"}</span>
      <SegmentBar segments={makeup.segments} height="h-3" highlight={highlight} onHighlight={onHighlight} />
    </div>
  )
}

/** One part: swatch, label, its estimated tokens and share; a meter of the share behind it. Unfolds its items, in tokens at the part's own ratio. */
function CategoryRow({ category, total, highlight, onHighlight }: {
  category: ContextCategory
  total: number
  highlight: Highlight
  onHighlight: (id: Highlight) => void
}) {
  const [open, setOpen] = useState(false)
  const items = category.items ?? []
  const color = categoryColor(category.id)
  const dimmed = highlight !== null && highlight !== category.id
  const images = category.images > 0 ? ` · ${category.images} img` : ""
  const itemTokens = (chars: number) => (category.chars > 0 ? Math.round(chars * (category.tokens / category.chars)) : 0)
  const body: ReactNode = <>
    <span aria-hidden="true" className="absolute inset-y-0.5 left-0 rounded-sm opacity-20" style={{ width: `${(category.tokens / Math.max(total, 1)) * 100}%`, backgroundColor: color }} />
    <span aria-hidden="true" className="relative size-2 shrink-0 rounded-[3px]" style={{ backgroundColor: color }} />
    <span className="relative min-w-0 flex-1 truncate text-left text-ink-muted">{category.label}</span>
    {items.length > 0 && <ChevronRight size={12} aria-hidden="true" className={cn("relative shrink-0 text-ink-faint transition-transform", open && "rotate-90")} />}
    <span className="relative w-24 shrink-0 text-right font-mono tabular-nums text-ink">{formatCount(category.tokens)}<span className="text-ink-faint">{images}</span></span>
    <span className="relative w-9 shrink-0 text-right font-mono tabular-nums text-ink-faint">{formatShare(category.tokens, total)}</span>
  </>
  const rowClass = cn("relative flex h-6 w-full items-center gap-2 rounded px-1.5 text-xs transition-opacity duration-150", dimmed && "opacity-40")
  const hover = { onMouseEnter: () => onHighlight(category.id), onMouseLeave: () => onHighlight(null) }
  return (
    <li>
      {items.length > 0 ? (
        <button
          type="button"
          aria-expanded={open}
          aria-label={`${category.label}: about ${category.tokens} tokens, ${items.length} parts`}
          onClick={() => setOpen(!open)}
          className={cn(rowClass, "hover:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:outline-divider-strong")}
          {...hover}
        >{body}</button>
      ) : <div className={rowClass} {...hover}>{body}</div>}
      {open && (
        <ul className="mb-1 ml-[1.15rem] border-l border-divider pl-2.5 pr-[3.125rem]">
          {items.slice(0, MAX_ITEMS).map((item) => (
            <li key={item.name} className="flex h-5 items-center gap-2 text-[11px]">
              <span className="min-w-0 flex-1 truncate font-mono text-ink-subtle">{item.name}</span>
              <span className="shrink-0 font-mono tabular-nums text-ink-muted">{formatCount(itemTokens(item.chars))}</span>
            </li>
          ))}
          {items.length > MAX_ITEMS && <li className="h-5 text-[11px] text-ink-faint">+{items.length - MAX_ITEMS} more</li>}
        </ul>
      )}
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
  const { contextWindow, usedTokens, compaction, totalChars, model } = breakdown
  const measured = !!contextWindow && usedTokens !== null
  const shown = breakdown.categories.filter((category) => category.chars > 0 || category.images > 0)
  const group = (name: ContextCategory["group"]) => shown.filter((category) => category.group === name)
  const sum = (categories: ContextCategory[]) => categories.reduce((total, category) => total + category.tokens, 0)
  const totalTokens = sum(breakdown.categories)
  const buffer = measured && compaction.enabled ? Math.min(compaction.reserveTokens, contextWindow) : 0
  const free = measured ? Math.max(contextWindow - usedTokens - buffer, 0) : 0
  const rows = (categories: ContextCategory[]) => categories.map((category) => (
    <CategoryRow key={category.id} category={category} total={totalTokens} highlight={highlight} onHighlight={setHighlight} />
  ))
  const groupLabel = (categories: ContextCategory[]) => `${formatCount(sum(categories))} tok · ${formatShare(sum(categories), totalTokens)}`

  return (
    <div className="flex flex-col gap-3 p-3">
      <header className="flex items-start justify-between gap-3 px-1.5">
        <div className="flex min-w-0 flex-col">
          <span className="font-mono text-lg leading-tight tabular-nums text-ink">
            {measured ? `${((usedTokens / contextWindow) * 100).toFixed(1)}%` : `~${formatCount(totalTokens)}`}
          </span>
          <span className="text-xs text-ink-muted">
            {measured ? `${formatCount(usedTokens)} of ${formatCount(contextWindow)} tokens` : "tokens, estimated until the first response"}
          </span>
        </div>
        <div className="flex min-w-0 flex-col items-end text-right">
          {model && <span className="max-w-[12rem] truncate text-xs text-ink-subtle">{model}</span>}
          {measured && <span className="font-mono text-xs tabular-nums text-ink-faint">{formatCount(totalChars)} chars</span>}
        </div>
      </header>
      <Bars breakdown={breakdown} highlight={highlight} onHighlight={setHighlight} />
      {group("prompt").length > 0 && <Group title="Prompt" right={groupLabel(group("prompt"))}>{rows(group("prompt"))}</Group>}
      {group("conversation").length > 0 && <Group title="Conversation" right={groupLabel(group("conversation"))}>{rows(group("conversation"))}</Group>}
      {measured && (
        <Group title="Window" right={`${formatCount(contextWindow)} tok`}>
          <WindowRow id="free" label="Free space" tokens={free} windowTokens={contextWindow} highlight={highlight} onHighlight={setHighlight} />
          {compaction.enabled && <WindowRow id="buffer" label="Compaction buffer" tokens={buffer} windowTokens={contextWindow} highlight={highlight} onHighlight={setHighlight} />}
        </Group>
      )}
    </div>
  )
}

/** `triggerContent` (the readout) as a button opening the breakdown below it, lined up with its right edge. */
export function ContextUsagePopover({ breakdown, triggerContent, triggerLabel, triggerClassName }: {
  breakdown: ContextBreakdown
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
      panelClassName="w-[25rem] max-h-[min(70vh,40rem)] overflow-y-auto"
    >
      <ContextBreakdownView breakdown={breakdown} />
    </PillPopover>
  )
}
