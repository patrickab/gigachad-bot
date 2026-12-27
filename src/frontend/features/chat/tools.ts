// The composer's tool table (labels, icons, defaults) and the label lookup for saved tool calls.
// Saved chats may hold calls of tools no longer offered (memory, mind maps, the workspace agent and others): they keep a label here.

import { Brain, FileText, Globe, LineChart, Network, Search, Sigma, Terminal, Workflow, Wrench, type LucideIcon } from "lucide-react"
import { MEMORY_TOOL_NAMES } from "@/lib/domain/memoryTool"
import type { ToolName } from "@/lib/domain/types"

interface ToolMeta {
  name: ToolName
  /** Entry in the composer's tool menu. */
  selectorLabel: string
  /** Heading above the tool call in the transcript. */
  cardLabel: string
  icon: LucideIcon
  defaultEnabled: boolean
  /** The older tool whose saved choice a tool new to that choice takes over: who switched plots off keeps them off. */
  follows?: string
}

/** The one place tool labels, icons and defaults live: composer, tool card and mode label all
 *  read this table, in this order. */
export const TOOLS: readonly ToolMeta[] = [
  { name: "web_search", selectorLabel: "Web Search", cardLabel: "Web search", icon: Globe, defaultEnabled: true },
  { name: "web_fetch", selectorLabel: "Read Web Pages", cardLabel: "Web page", icon: FileText, defaultEnabled: true, follows: "web_search" },
  { name: "show_plot", selectorLabel: "Interactive Plot", cardLabel: "Interactive plot", icon: LineChart, defaultEnabled: true, follows: "sandbox_plot" },
]

type ToolDisplay = { icon: LucideIcon; label: string }

const RETIRED_MEMORY_DISPLAY: ToolDisplay = { icon: Brain, label: "Memory" }
const RETIRED_DISPLAY: Record<string, ToolDisplay> = {
  deep_research: { icon: Search, label: "Deep research" },
  sandbox_plot: { icon: LineChart, label: "Interactive plot" },
  diagram: { icon: Workflow, label: "Diagram" },
  mindmap: { icon: Network, label: "Mind map" },
  latex_ocr: { icon: Sigma, label: "LaTeX OCR" },
  workspace_agent: { icon: Terminal, label: "Workspace agent" },
}

/** Keyed for lookup by a saved call's name, which an older chat may no longer match. */
const TOOL_DISPLAY: Partial<Record<string, ToolDisplay>> = {
  ...Object.fromEntries(TOOLS.map((tool) => [tool.name, { icon: tool.icon, label: tool.cardLabel }])),
  ...RETIRED_DISPLAY,
  ...Object.fromEntries(MEMORY_TOOL_NAMES.map((name) => [name, RETIRED_MEMORY_DISPLAY])),
}

/** Icon and card label of a saved call's tool. Unknown saved names keep the raw name and a neutral icon. */
export function toolDisplay(name: string): ToolDisplay {
  return TOOL_DISPLAY[name] ?? { icon: Wrench, label: name }
}
