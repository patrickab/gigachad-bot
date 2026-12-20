// The top bar's context readout as a trigger, opening what a Pi session's context is made of (the breakdown of ./contextUsage).
// - Shows the window as a bar, then the prompt and conversation parts; system prompt sections, context files and tools unfold below
//   their rows. Tools unfold by origin (built-in, then MCP per server, via `toolGroups`) once any is an MCP tool
// - Hovering a row or a bar segment singles it out in both
// - Token counts are the extension's estimates; an item's tokens use its part's own chars-per-token ratio
// - The list stays mounted while an item is inspected, so expanded rows survive; only the scroll position is restored
"use client"

import { ArrowLeft, ChevronRight } from "lucide-react"
import { useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { PillPopover, usePillPopover } from "@/components/ui/PillPopover"
import { cn } from "@/lib/utils"
import { contextBar, formatCount, formatShare, toolGroups, type ContextBarSegment, type ContextBreakdown, type ContextCategory, type ContextCategoryId, type ContextItem } from "./contextUsage"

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
/** An item opened for inspection: its text, with the part it belongs to. */
interface Inspected { category: ContextCategory; item: ContextItem }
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
function CategoryRow({ category, total, highlight, onHighlight, onInspect }: {
  category: ContextCategory
  total: number
  highlight: Highlight
  onHighlight: (id: Highlight) => void
  onInspect: (inspected: Inspected) => void
}) {
  const [open, setOpen] = useState(false)
  const items = category.items ?? []
  const color = categoryColor(category.id)
  const dimmed = highlight !== null && highlight !== category.id
  const images = category.images > 0 ? ` · ${category.images} img` : ""
  const itemTokens = (chars: number) => (category.chars > 0 ? Math.round(chars * (category.tokens / category.chars)) : 0)
  // Tools unfold by origin (built-in, then each MCP server) once any is an MCP tool.
  const groups = category.id === "tools" ? toolGroups(category) : []
  const itemLine = (item: ContextItem) => (
    <ItemLine key={item.name} item={item} tokens={itemTokens(item.chars)} onInspect={item.text === undefined ? undefined : () => onInspect({ category, item })} />
  )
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
          {groups.some((group) => group.server !== null)
            ? groups.map((group) => (
                <li key={group.server ?? ""}>
                  <div className="flex h-5 items-center gap-2 text-[10px] font-medium uppercase tracking-wider text-ink-faint">
                    <span className="min-w-0 flex-1 truncate">{group.server === null ? "Built-in" : `MCP · ${group.server}`}</span>
                    <span className="shrink-0 font-mono normal-case tracking-normal tabular-nums">{formatCount(group.tokens)} · {formatShare(group.tokens, total)}</span>
                  </div>
                  <ul>{group.items.map(itemLine)}</ul>
                </li>
              ))
            : items.map(itemLine)}
        </ul>
      )}
    </li>
  )
}

/** One part of a category: its name and tokens, a button inspecting its text when the extension sent it. */
function ItemLine({ item, tokens, onInspect }: { item: ContextItem; tokens: number; onInspect?: () => void }) {
  const content = <>
    <span className="min-w-0 flex-1 truncate text-left font-mono text-ink-subtle" title={item.name}>{item.name}</span>
    <span className="shrink-0 font-mono tabular-nums text-ink-muted">{formatCount(tokens)}</span>
  </>
  return (
    <li>
      {onInspect ? (
        <button
          type="button"
          aria-label={`Inspect ${item.name}`}
          onClick={onInspect}
          className="flex h-5 w-full items-center gap-2 rounded px-1 -mx-1 text-[11px] hover:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:outline-divider-strong"
        >{content}</button>
      ) : <div className="flex h-5 items-center gap-2 text-[11px]">{content}</div>}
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
const TAG_LINE = /^\s*<\/?[\w-]+(?:\s[^>]*)?>\s*$/
const tagText = (text: string, tag: string) => new RegExp(`<${tag}>([\\s\\S]*?)</${tag}>`).exec(text)?.[1]?.trim()

/**
 * Prompt text as markdown. A line holding only a tag (`<tools>`) starts an HTML block in which markdown stays literal until a blank line,
 * so such lines get blank lines around them and lose their indent. A `<skill>` becomes its name, description and location.
 */
function promptMarkdown(category: ContextCategory, text: string): string {
  const name = category.id === "skills" ? tagText(text, "name") : undefined
  if (name !== undefined && text.trimStart().startsWith("<skill>")) {
    const location = tagText(text, "location")
    return `**${name}**\n\n${tagText(text, "description") ?? ""}${location ? `\n\n\`${location}\`` : ""}`
  }
  return text.split("\n").map((line) => (TAG_LINE.test(line) ? `\n${line.trim()}\n` : line)).join("\n")
}

/** One part's text, read-only, with a way back to the breakdown. */
function ItemInspector({ inspected, onBack }: { inspected: Inspected; onBack: () => void }) {
  const { category, item } = inspected
  const tokens = category.chars > 0 ? Math.round(item.chars * (category.tokens / category.chars)) : 0
  // Tool declarations are JSON; everything else is prose the model reads as markdown.
  const markdown = category.id !== "tools"
  const [raw, setRaw] = useState(false)
  return (
    <div className="flex flex-col gap-2 p-3">
      <button type="button" onClick={onBack} className="flex items-center gap-1.5 self-start rounded px-1.5 py-0.5 text-xs text-ink-muted hover:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:outline-divider-strong">
        <ArrowLeft size={12} aria-hidden="true" />{category.label}
      </button>
      <div className="flex items-baseline justify-between gap-3 px-1.5">
        <span className="min-w-0 break-all font-mono text-xs text-ink">{item.name}</span>
        <span className="shrink-0 font-mono text-xs tabular-nums text-ink-faint">{formatCount(tokens)} tok · {formatCount(item.chars)} chars</span>
      </div>
      {markdown && (
        <button type="button" aria-pressed={raw} onClick={() => setRaw(!raw)} className="self-end rounded px-1.5 py-0.5 text-[11px] text-ink-muted hover:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:outline-divider-strong">
          {raw ? "Rendered" : "Raw"}
        </button>
      )}
      {markdown && !raw
        ? <div className="max-h-[28rem] overflow-auto px-1.5 text-sm"><LaTeXMarkdown content={promptMarkdown(category, item.text ?? "")} compact /></div>
        : <pre className="max-h-[28rem] overflow-auto whitespace-pre-wrap break-words rounded bg-hover p-2 font-mono text-[11px] leading-snug text-ink-subtle">{item.text}</pre>}
    </div>
  )
}

export function ContextBreakdownView({ breakdown }: { breakdown: ContextBreakdown }) {
  const [highlight, setHighlight] = useState<Highlight>(null)
  const [inspected, setInspected] = useState<Inspected | null>(null)
  const root = useRef<HTMLDivElement>(null)
  const scrollTop = useRef(0)
  const scroller = () => root.current?.closest<HTMLElement>(".overflow-y-auto") ?? null
  const inspect = (next: Inspected) => { scrollTop.current = scroller()?.scrollTop ?? 0; setInspected(next) }
  // The list stays mounted while an item is open, so expanded rows survive; only the scroll position needs restoring.
  useLayoutEffect(() => { const el = scroller(); if (el) el.scrollTop = inspected ? 0 : scrollTop.current }, [inspected])
  const { contextWindow, usedTokens, compaction, totalChars, model } = breakdown
  const measured = !!contextWindow && usedTokens !== null
  const shown = breakdown.categories.filter((category) => category.chars > 0 || category.images > 0)
  const group = (name: ContextCategory["group"]) => shown.filter((category) => category.group === name)
  const sum = (categories: ContextCategory[]) => categories.reduce((total, category) => total + category.tokens, 0)
  const totalTokens = sum(breakdown.categories)
  const buffer = measured && compaction.enabled ? Math.min(compaction.reserveTokens, contextWindow) : 0
  const free = measured ? Math.max(contextWindow - usedTokens - buffer, 0) : 0
  const rows = (categories: ContextCategory[]) => categories.map((category) => (
    <CategoryRow key={category.id} category={category} total={totalTokens} highlight={highlight} onHighlight={setHighlight} onInspect={inspect} />
  ))
  const groupLabel = (categories: ContextCategory[]) => `${formatCount(sum(categories))} tok · ${formatShare(sum(categories), totalTokens)}`

  return (<>
    {inspected && <ItemInspector inspected={inspected} onBack={() => setInspected(null)} />}
    <div ref={root} hidden={!!inspected} className="flex flex-col gap-3 p-3">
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
  </>)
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
      panelClassName="w-[30rem] max-w-[95vw] max-h-[min(80vh,44rem)] overflow-y-auto"
    >
      <ContextBreakdownView breakdown={breakdown} />
    </PillPopover>
  )
}
