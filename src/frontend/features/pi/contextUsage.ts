/**
 * What a Pi session's context is made of, from the user's Pi extension `context-usage`
 * (`~/.pi/agent/extensions/context-usage/`, README "Contract with gigachad"): exact characters per part, next to Pi's token measurement.
 *
 * - Consumes the extension's `context_usage` widget: one line, the event `{type: "context_usage", version: 1, breakdown}` as JSON.
 *   pi-host keeps the last one in the attach snapshot's `ui.widgets`, live `setWidget` records replace it. On a thread, each
 *   `setWidget` is a Pi harness item `widget/context_usage` with the lines in its payload: the latest one counts
 * - Provides the wire shapes, `parseContextUsage` (lenient: unknown fields ignored, a malformed line is no breakdown), `contextBar`,
 *   the window as shares for the popover's bar, and `toolGroups`, the tools part split into built-in tools and MCP tools per server
 * - An MCP tool is declared to the model as `mcp__<server>__<tool>` (the engine's Pi threads); every other tool name is built in
 * - Characters are exact. A category's `tokens` is the extension's estimate: once Pi measured, `usedTokens` split by character share
 *   (so they add up to it), before that the model's learned chars per token. The bar splits `usedTokens` by character share
 */

import type { ThreadItem } from "@/lib/client"
import { isRecord } from "@/lib/utils"

export const CONTEXT_USAGE_WIDGET_KEY = "context_usage"
const CONTEXT_USAGE_ITEM_TYPE = `widget/${CONTEXT_USAGE_WIDGET_KEY}`

export type ContextCategoryId =
  | "system" | "contextFiles" | "skills" | "tools"
  | "user" | "assistant" | "thinking" | "toolCalls" | "toolResults" | "summaries" | "other"

/** `text` is the part as the model gets it, for inspection; absent from an older extension. */
export interface ContextItem { name: string; chars: number; text?: string }

/** Chars per token when a category carries no estimate and Pi has not measured: the extension's default. */
const DEFAULT_CHARS_PER_TOKEN = 4

export interface ContextCategory {
  id: ContextCategoryId
  label: string
  group: "prompt" | "conversation"
  chars: number
  /** Estimated tokens, see the header. */
  tokens: number
  /** Image blocks, not part of `chars`. */
  images: number
  /** Its parts, largest first: system prompt sections, context file paths, skills, tool names. */
  items?: ContextItem[]
}

export interface ContextBreakdown {
  /** `provider/id`. */
  model: string | null
  contextWindow: number | null
  /** Pi's measurement in tokens, null before the first response. */
  usedTokens: number | null
  /** Auto-compaction starts once fewer than `reserveTokens` of the window are free. */
  compaction: { enabled: boolean; reserveTokens: number }
  totalChars: number
  categories: ContextCategory[]
}

const IDS = new Set<string>(["system", "contextFiles", "skills", "tools", "user", "assistant", "thinking", "toolCalls", "toolResults", "summaries", "other"])

const isNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value)
const numberOrNull = (value: unknown): number | null => (isNumber(value) ? value : null)

function parseCategory(value: unknown): (Omit<ContextCategory, "tokens"> & { tokens: number | null }) | null {
  const raw = value as Record<string, unknown> | null
  if (typeof raw !== "object" || raw === null || typeof raw.id !== "string" || !IDS.has(raw.id) || !isNumber(raw.chars)) return null
  const items = Array.isArray(raw.items)
    ? raw.items
        .filter((item): item is ContextItem => typeof item?.name === "string" && isNumber(item?.chars))
        .map(({ name, chars, text }) => ({ name, chars, ...(typeof text === "string" ? { text } : {}) }))
    : undefined
  return {
    id: raw.id as ContextCategoryId,
    label: typeof raw.label === "string" ? raw.label : raw.id,
    group: raw.group === "prompt" ? "prompt" : "conversation",
    chars: raw.chars,
    tokens: numberOrNull(raw.tokens),
    images: isNumber(raw.images) ? raw.images : 0,
    ...(items ? { items } : {}),
  }
}

/** The breakdown a `context_usage` widget carries; null without lines, for another version or a malformed line. */
export function parseContextUsage(lines: readonly string[] | undefined): ContextBreakdown | null {
  if (!lines?.length) return null
  try {
    const event = JSON.parse(lines[0]!) as { type?: unknown; version?: unknown; breakdown?: Record<string, unknown> }
    const raw = event.breakdown
    if (event.type !== "context_usage" || event.version !== 1 || typeof raw !== "object" || raw === null || !Array.isArray(raw.categories)) return null
    const parsed = raw.categories.map(parseCategory).filter((category) => category !== null)
    const totalChars = parsed.reduce((sum, category) => sum + category.chars, 0)
    const usedTokens = numberOrNull(raw.usedTokens)
    const ratio = usedTokens && totalChars > 0 ? totalChars / usedTokens : DEFAULT_CHARS_PER_TOKEN
    const categories = parsed.map((category) => ({ ...category, tokens: category.tokens ?? Math.round(category.chars / ratio) }))
    const compaction = raw.compaction as Record<string, unknown> | undefined
    return {
      model: typeof raw.model === "string" ? raw.model : null,
      contextWindow: numberOrNull(raw.contextWindow),
      usedTokens,
      compaction: { enabled: compaction?.enabled !== false, reserveTokens: isNumber(compaction?.reserveTokens) ? compaction.reserveTokens : 0 },
      totalChars,
      categories,
    }
  } catch {
    return null
  }
}

function isContextUsageWidget(item: ThreadItem): boolean {
  return item.kind === "harness" && item.harness === "pi" && item.type === CONTEXT_USAGE_ITEM_TYPE
}

/** The breakdown of a Pi thread's latest `context_usage` widget item; null without one, or when it was cleared. */
export function threadContextBreakdown(items: readonly ThreadItem[]): ContextBreakdown | null {
  const widget = items.findLast(isContextUsageWidget)
  if (widget?.kind !== "harness" || !isRecord(widget.payload) || !Array.isArray(widget.payload.lines)) return null
  const lines = widget.payload.lines.filter((line): line is string => typeof line === "string")
  return parseContextUsage(lines)
}

/** A bar segment: a category, the free space, or the compaction buffer. `share` is of the whole bar, 0..1. */
export interface ContextBarSegment { id: ContextCategoryId | "free" | "buffer"; share: number }

export interface ContextBar {
  segments: ContextBarSegment[]
  /** The bar is the window (tokens known): categories fill `usedTokens`, then free space and buffer. Else categories by characters only. */
  measured: boolean
  /** Where auto-compaction starts, 0..1 of the bar; null when it is off or the window is unknown. */
  compactAt: number | null
}

/** The window as shares: every non-empty category, then free space and the compaction buffer once Pi measured the tokens. */
export function contextBar(breakdown: ContextBreakdown): ContextBar {
  const { contextWindow, usedTokens, compaction, totalChars } = breakdown
  const filled = breakdown.categories.filter((category) => category.chars > 0)
  const measured = !!contextWindow && usedTokens !== null
  if (!measured || totalChars === 0) {
    return {
      segments: totalChars === 0 ? [] : filled.map(({ id, chars }) => ({ id, share: chars / totalChars })),
      measured: false,
      compactAt: null,
    }
  }
  const used = Math.min(usedTokens, contextWindow) / contextWindow
  const buffer = compaction.enabled ? Math.min(compaction.reserveTokens / contextWindow, 1 - used) : 0
  return {
    segments: [
      ...filled.map(({ id, chars }) => ({ id, share: used * (chars / totalChars) })),
      { id: "free" as const, share: Math.max(1 - used - buffer, 0) },
      ...(buffer > 0 ? [{ id: "buffer" as const, share: buffer }] : []),
    ],
    measured: true,
    compactAt: compaction.enabled ? 1 - compaction.reserveTokens / contextWindow : null,
  }
}

const MCP_TOOL_NAME = /^mcp__(.+?)__(.+)$/

/** The tools of one origin: Pi's built-in and extension tools (`server` null), or one MCP server's, items named by tool. */
export interface ToolGroup {
  server: string | null
  chars: number
  /** The tools part's tokens by this group's share of the items' characters: the groups' tokens add up to the part's. */
  tokens: number
  /** Largest first. */
  items: ContextItem[]
}

/** The `tools` part's items grouped by origin: built-in first, then MCP servers, largest first. Empty without items. */
export function toolGroups(tools: ContextCategory): ToolGroup[] {
  const byServer = new Map<string | null, ContextItem[]>([[null, []]])
  for (const item of tools.items ?? []) {
    const mcpTool = MCP_TOOL_NAME.exec(item.name)
    const server = mcpTool ? mcpTool[1]! : null
    const groupItem = mcpTool ? { ...item, name: mcpTool[2]! } : item
    byServer.set(server, [...(byServer.get(server) ?? []), groupItem])
  }
  const groups = [...byServer]
    .filter(([, items]) => items.length > 0)
    .map(([server, items]) => ({
      server,
      chars: items.reduce((sum, item) => sum + item.chars, 0),
      items: items.toSorted((a, b) => b.chars - a.chars),
    }))
    .toSorted((a, b) => Number(a.server !== null) - Number(b.server !== null) || b.chars - a.chars)
  const itemChars = groups.reduce((sum, group) => sum + group.chars, 0)
  // Rounding the running total keeps every group's tokens whole and their sum exactly the part's.
  const tokensThrough = (chars: number) => (itemChars > 0 ? Math.round((chars / itemChars) * tools.tokens) : 0)
  let charsBefore = 0
  return groups.map((group) => {
    const tokens = tokensThrough(charsBefore + group.chars) - tokensThrough(charsBefore)
    charsBefore += group.chars
    return { ...group, tokens }
  })
}

/** `950`, `11.5k`, `388k`, `1.05M`: three significant digits at most. */
export function formatCount(value: number): string {
  const scale = (n: number, unit: string) => `${Number(n.toPrecision(3))}${unit}`
  if (value < 1_000) return String(value)
  if (value < 999_500) return scale(value / 1_000, "k")
  return scale(value / 1_000_000, "M")
}

/** `37%`, `<1%` for a non-zero share under one percent, `0%`. */
export function formatShare(part: number, whole: number): string {
  if (whole <= 0 || part <= 0) return "0%"
  const percent = (part / whole) * 100
  return percent < 1 ? "<1%" : `${Math.round(percent)}%`
}
