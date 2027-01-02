/** Registry for a tool's own row in place of, or around, the default one. After pi-web.dev's `resolve(toolName, next)` chain. */
import type { LucideIcon } from "lucide-react"
import type { ReactNode } from "react"
import { toolBaseName } from "./format"
import type { ToolCall, ToolRun } from "./types"

export type ToolRenderer = (call: ToolCall, run: ToolRun | undefined, next: () => ReactNode) => ReactNode
/** How a row shows its tool instead of the raw name and category icon. */
export interface ToolDisplay {
  label: string
  icon: LucideIcon
}

const toolRenderers = new Map<string, ToolRenderer>()

/** Render `toolName`'s calls with `render`, replacing an earlier registration. */
export function registerToolRenderer(toolName: string, render: ToolRenderer): void {
  toolRenderers.set(toolName, render)
}

/** `call` through the renderer of its full or else its base name, which gets `fallback` as `next`; `fallback()` without one. */
export function renderToolCall(call: ToolCall, run: ToolRun | undefined, fallback: () => ReactNode): ReactNode {
  const render = toolRenderers.get(call.name) ?? toolRenderers.get(toolBaseName(call.name))
  return render ? render(call, run, fallback) : fallback()
}
