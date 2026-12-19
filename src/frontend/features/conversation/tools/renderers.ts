/**
 * The tool rows' extension points, shared by the Pi transcript and the chat: native React UI for a tool, its display name,
 * and the rendering of a tool's text output by kind (e.g. `text/html`, registered by htmlOutput.tsx).
 *
 * - An output renderer decides per output whether its kind applies and returns `next()` when it does not; the kinds
 *   chain in registration order, ending in the caller's fallback; a later registration of a kind replaces the earlier one
 * - A tool renderer replaces the default tool row, wraps it (`next()`), or passes per call by returning `next()`
 * - Registrations are side effects of importing the registering module; a feature registers its own tools, the app shell loads the ones another feature's rows need
 *
 * After pi-web.dev's `resolve(toolName, next)` chain.
 */
import type { LucideIcon } from "lucide-react"
import type { ReactNode } from "react"
import type { ToolCall, ToolRun } from "./types"

export type ToolRenderer = (call: ToolCall, run: ToolRun | undefined, next: () => ReactNode) => ReactNode
/** How a row shows its tool instead of the raw name and category icon. */
export interface ToolDisplay {
  label: string
  icon: LucideIcon
}

const toolRenderers = new Map<string, ToolRenderer>()

/** Render `toolName`'s calls with `render`, in place of an earlier registration of that name. */
export function registerToolRenderer(toolName: string, render: ToolRenderer): void {
  toolRenderers.set(toolName, render)
}

/** `call` through its tool's renderer, which gets `fallback` (the default row) as `next`; `fallback()` without one. */
export function renderToolCall(call: ToolCall, run: ToolRun | undefined, fallback: () => ReactNode): ReactNode {
  const render = toolRenderers.get(call.name)
  return render ? render(call, run, fallback) : fallback()
}

export type OutputRenderer = (content: string, next: () => ReactNode) => ReactNode

const outputRenderers = new Map<string, OutputRenderer>()

/** Render tool output of `kind` with `render`, in place of an earlier registration of that kind. */
export function registerOutputRenderer(kind: string, render: OutputRenderer): void {
  outputRenderers.set(kind, render)
}

/** A tool's text output through the output renderers, each passing on by `next()`; `fallback()` when none renders it. */
export function renderToolOutput(content: string, fallback: () => ReactNode): ReactNode {
  const renderers = [...outputRenderers.values()]
  const renderFrom = (index: number): ReactNode =>
    index < renderers.length ? renderers[index](content, () => renderFrom(index + 1)) : fallback()
  return renderFrom(0)
}
