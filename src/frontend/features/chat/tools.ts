// How chat tools look and start: labels, icons and defaults of the known ones, and the label lookup for saved tool calls.
// - Which tools exist is the server's answer (`chatToolsResource`, from `CHAT_TOOLS` in `genai-host/src/tools/chatTools.ts`).
//   One without an entry here gets a label from its name and a neutral icon, and starts enabled
// Saved chats may hold calls of tools no longer offered (memory, mind maps, the workspace agent and others): they keep a label here.

import { Brain, FileText, Globe, LineChart, Network, Search, Sigma, Terminal, Workflow, Wrench, type LucideIcon } from "lucide-react"
import { MEMORY_TOOL_NAMES } from "@/lib/domain/memoryTool"

interface ToolMeta {
  name: string
  /** Entry in the composer's tool menu. */
  selectorLabel: string
  /** Heading above the tool call in the transcript. */
  cardLabel: string
  icon: LucideIcon
  defaultEnabled: boolean
  /** The older tool whose saved choice a tool new to that choice takes over: who switched plots off keeps them off. */
  follows?: string
}

/** The tools with a look of their own, in the menu's order. */
export const TOOLS: readonly ToolMeta[] = [
  { name: "web_search", selectorLabel: "Web Search", cardLabel: "Web search", icon: Globe, defaultEnabled: true },
  { name: "web_fetch", selectorLabel: "Read Web Pages", cardLabel: "Web page", icon: FileText, defaultEnabled: true, follows: "web_search" },
  { name: "show_plot", selectorLabel: "Interactive Plot", cardLabel: "Interactive plot", icon: LineChart, defaultEnabled: true, follows: "sandbox_plot" },
  { name: "memory_tree", selectorLabel: "Memory: Topics", cardLabel: "Memory topics", icon: Brain, defaultEnabled: true },
  { name: "memory_read", selectorLabel: "Memory: Read", cardLabel: "Memory read", icon: Brain, defaultEnabled: true },
  { name: "memory_remember", selectorLabel: "Memory: Save", cardLabel: "Memory saved", icon: Brain, defaultEnabled: true },
  { name: "memory_edit", selectorLabel: "Memory: Edit", cardLabel: "Memory edited", icon: Brain, defaultEnabled: true },
]
/** Offered to some logins only: not listed before the server has answered. */
const HOST_TOOL_PREFIX = "memory_"

/** `memory_tree` -> `Memory tree` */
function labelOf(name: string): string {
  const words = name.replaceAll("_", " ")
  return words.charAt(0).toUpperCase() + words.slice(1)
}

/** The offered tools as the menu lists them: the known ones first. Until the server has answered (undefined) the known ones stand in. */
export function chatTools(offered: readonly string[] | undefined): readonly ToolMeta[] {
  if (!offered) return TOOLS.filter((tool) => !tool.name.startsWith(HOST_TOOL_PREFIX))
  const isKnown = (name: string) => TOOLS.some((tool) => tool.name === name)
  return [
    ...TOOLS.filter((tool) => offered.includes(tool.name)),
    ...offered.filter((name) => !isKnown(name)).map((name) => ({ name, selectorLabel: labelOf(name), cardLabel: labelOf(name), icon: Wrench, defaultEnabled: true })),
  ]
}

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

/** Icon and card label of a saved call's tool. A tool without an entry gets a label from its name and a neutral icon. */
export function toolDisplay(name: string): ToolDisplay {
  return TOOL_DISPLAY[name] ?? { icon: Wrench, label: labelOf(name) }
}
