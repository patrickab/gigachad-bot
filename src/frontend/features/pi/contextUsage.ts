/**
 * What a thread's context is made of, as the top bar's context popover shows it: the parts of the harness-neutral breakdown
 * (`fetchThreadContextBreakdown` of `@/lib/client`, contract richer-thread-shapes) and the window as bar shares.
 *
 * - Consumes `ContextBreakdown` as the backend answers it; every optional field (per-tool rows, skills, the conversation split,
 *   the compaction reserve) yields its rows only when present
 * - Parts: system prompt (its skills as detail, their tokens are inside it), context files, tools (built-in tools, then one group
 *   per MCP server once any server is listed), then the conversation split into its parts, or one conversation row without the split
 * - The conversation split is counted on its own and need not sum to `conversation.tokens`: the bar normalises the parts to `usedTokens`
 * - `estimated` marks a count the harness did not measure; a part built from several counts is estimated when any of them is
 * - `formatCount` and `formatShare` are shared by the fold and prune marks and the factory docs
 */

import type { ContextBreakdown } from "@/lib/client"

export type { ContextBreakdown }

export type ContextPartId =
  | "system" | "contextFiles" | "tools" | "conversation"
  | "user" | "assistant" | "thinking" | "toolCalls" | "toolResults" | "other"

type TokenCount = ContextBreakdown["systemPrompt"]

/** One row under a part: a skill, a context file, a tool. */
export interface ContextDetail { name: string; tokens: number; estimated: boolean }

/** The tools of one origin: the harness's built-in tools (`server` null) or one MCP server's. */
export interface ToolGroup { server: string | null; tokens: number; estimated: boolean; items: ContextDetail[] }

export interface ContextPart {
  id: ContextPartId
  label: string
  group: "prompt" | "conversation"
  tokens: number
  estimated: boolean
  /** Its rows, largest first; empty when the breakdown carries none. */
  items: ContextDetail[]
  /** Tools only, once an MCP server is listed: built-in first, then the servers, largest first. Replaces `items`. */
  toolGroups?: ToolGroup[]
}

const CONVERSATION_PARTS = [
  ["user", "User"], ["assistant", "Assistant"], ["thinking", "Thinking"],
  ["toolCalls", "Tool calls"], ["toolResults", "Tool results"], ["other", "Other"],
] as const satisfies readonly (readonly [ContextPartId, string])[]

const byTokensDescending = <T extends { tokens: number }>(entries: readonly T[]): T[] => entries.toSorted((a, b) => b.tokens - a.tokens)

function detailsOf(counts: readonly ({ name: string } & TokenCount)[] | null | undefined): ContextDetail[] {
  return byTokensDescending((counts ?? []).map(({ name, tokens, estimated }) => ({ name, tokens, estimated })))
}

function sumOf(counts: readonly TokenCount[]): TokenCount {
  return {
    tokens: counts.reduce((sum, count) => sum + count.tokens, 0),
    estimated: counts.some((count) => count.estimated),
  }
}

function toolsPart(breakdown: ContextBreakdown): ContextPart {
  const { builtinTools, mcpServers } = breakdown
  const builtinItems = detailsOf(builtinTools.tools)
  const total = sumOf([builtinTools, ...mcpServers])
  const part: ContextPart = { id: "tools", label: "Tools", group: "prompt", ...total, items: builtinItems }
  if (mcpServers.length === 0) return part
  const builtinGroup: ToolGroup = { server: null, tokens: builtinTools.tokens, estimated: builtinTools.estimated, items: builtinItems }
  const serverGroups = byTokensDescending(mcpServers).map((server) => ({
    server: server.name, tokens: server.tokens, estimated: server.estimated, items: detailsOf(server.tools),
  }))
  const isBuiltinShown = builtinTools.tokens > 0 || builtinItems.length > 0
  return { ...part, items: [], toolGroups: [...(isBuiltinShown ? [builtinGroup] : []), ...serverGroups] }
}

function conversationParts(breakdown: ContextBreakdown): ContextPart[] {
  const split = breakdown.conversationParts
  if (!split) return [{ id: "conversation", label: "Conversation", group: "conversation", ...breakdown.conversation, items: [] }]
  return CONVERSATION_PARTS.flatMap(([id, label]) => {
    const count = split[id]
    return count ? [{ id, label, group: "conversation" as const, tokens: count.tokens, estimated: count.estimated, items: [] }] : []
  })
}

/** The breakdown's parts in the popover's order: prompt parts, then the conversation's. Empty parts are kept, the view drops them. */
export function contextParts(breakdown: ContextBreakdown): ContextPart[] {
  const contextFiles = breakdown.contextFiles.map(({ path, tokens, estimated }) => ({ name: path, tokens, estimated }))
  return [
    { id: "system", label: "System prompt", group: "prompt", ...breakdown.systemPrompt, items: detailsOf(breakdown.skills) },
    { id: "contextFiles", label: "Context files", group: "prompt", ...sumOf(contextFiles), items: byTokensDescending(contextFiles) },
    toolsPart(breakdown),
    ...conversationParts(breakdown),
  ]
}

/** A bar segment: a part, the free space, or the compaction buffer. `share` is of the whole bar, 0..1. */
export interface ContextBarSegment { id: ContextPartId | "free" | "buffer"; share: number }

export interface ContextBar {
  segments: ContextBarSegment[]
  /** The bar is the window (its size known): parts fill `usedTokens`, then free space and buffer. Else the parts alone. */
  measured: boolean
  /** Where auto-compaction starts, 0..1 of the bar; null without a reserve or a known window. */
  compactAt: number | null
}

/** The window as shares: every non-empty part by its tokens, then free space and the compaction buffer once the window is known. */
export function contextBar(breakdown: ContextBreakdown): ContextBar {
  const { usedTokens, windowTokens, compactionReserveTokens } = breakdown
  const filled = contextParts(breakdown).filter((part) => part.tokens > 0)
  const partTokens = filled.reduce((sum, part) => sum + part.tokens, 0)
  if (!windowTokens || partTokens === 0) {
    return { segments: filled.map(({ id, tokens }) => ({ id, share: tokens / partTokens })), measured: false, compactAt: null }
  }
  const used = Math.min(usedTokens, windowTokens) / windowTokens
  const reserve = compactionReserveTokens ?? null
  const buffer = reserve === null ? 0 : Math.min(reserve / windowTokens, 1 - used)
  return {
    segments: [
      ...filled.map(({ id, tokens }) => ({ id, share: used * (tokens / partTokens) })),
      { id: "free" as const, share: Math.max(1 - used - buffer, 0) },
      ...(buffer > 0 ? [{ id: "buffer" as const, share: buffer }] : []),
    ],
    measured: true,
    compactAt: reserve === null ? null : 1 - reserve / windowTokens,
  }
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
