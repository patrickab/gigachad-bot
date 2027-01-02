// How chat tools look and start: labels, icons and defaults, also for saved calls of tools no longer offered.
// The server says which tools exist; one without an entry here gets a label from its name and starts enabled.

import { Brain, FileText, Globe, LineChart, Network, Search, Sigma, Workflow, Wrench, type LucideIcon } from "lucide-react"
import type { UserSettings } from "@/lib/settings/userSettings"

interface ToolMeta {
  name: string
  selectorLabel: string
  cardLabel: string
  icon: LucideIcon
  defaultEnabled: boolean
  /** The older tool whose saved choice a tool new to that choice takes over: who switched plots off keeps them off. */
  follows?: string
}

/** In the menu's order. */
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

/** The offered tools, known ones first; while `offered` is undefined the known ones stand in. */
export function chatTools(offered: readonly string[] | undefined): readonly ToolMeta[] {
  if (!offered) return TOOLS.filter((tool) => !tool.name.startsWith(HOST_TOOL_PREFIX))
  const isKnown = (name: string) => TOOLS.some((tool) => tool.name === name)
  return [
    ...TOOLS.filter((tool) => offered.includes(tool.name)),
    ...offered.filter((name) => !isKnown(name)).map((name) => ({ name, selectorLabel: labelOf(name), cardLabel: labelOf(name), icon: Wrench, defaultEnabled: true })),
  ]
}

/** The user's saved choice, else the defaults; a tool new to that choice starts by default, or as the tool it follows. */
export function startingTools(tools: readonly ToolMeta[], saved: UserSettings["enabled_tools"]): string[] {
  const isKnown = (name: string) => saved?.known.includes(name) ?? false
  const isOn = (name: string) => saved?.enabled.includes(name) ?? false
  return tools
    .filter((tool) => {
      if (isKnown(tool.name)) return isOn(tool.name)
      return tool.follows && isKnown(tool.follows) ? isOn(tool.follows) : tool.defaultEnabled
    })
    .map((tool) => tool.name)
}

type ToolDisplay = { icon: LucideIcon; label: string }

const RETIRED_DISPLAY: Record<string, ToolDisplay> = {
  deep_research: { icon: Search, label: "Deep research" },
  sandbox_plot: { icon: LineChart, label: "Interactive plot" },
  diagram: { icon: Workflow, label: "Diagram" },
  mindmap: { icon: Network, label: "Mind map" },
  latex_ocr: { icon: Sigma, label: "LaTeX OCR" },
}

const TOOL_DISPLAY: Partial<Record<string, ToolDisplay>> = {
  ...Object.fromEntries(TOOLS.map((tool) => [tool.name, { icon: tool.icon, label: tool.cardLabel }])),
  ...RETIRED_DISPLAY,
}

export function toolDisplay(name: string): ToolDisplay {
  return TOOL_DISPLAY[name] ?? { icon: Wrench, label: labelOf(name) }
}
