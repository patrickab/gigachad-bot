// The composer's tool table (labels, icons, defaults) and the label lookup for saved tool calls.
// Saved chats may hold calls of tools no longer offered (the retired memory tools): they keep a label here.

import { Brain, Globe, GraduationCap, LineChart, Network, Search, Sigma, Terminal, Workflow, Wrench, type LucideIcon } from "lucide-react"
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
  /** Acts on the machine owner's host: offered to host logins only. */
  hostOnly?: boolean
}

/** The one place tool labels, icons and defaults live: composer, tool card and mode label all
 *  read this table, in this order. The workspace agent stays opt-in because it executes code
 *  and persists state. Learn sessions start on LearnHarness, which only host logins reach. */
export const TOOLS: readonly ToolMeta[] = [
  { name: "deep_research", selectorLabel: "Deep Research", cardLabel: "Deep research", icon: Search, defaultEnabled: true },
  { name: "web_search", selectorLabel: "Web Search", cardLabel: "Web search", icon: Globe, defaultEnabled: true },
  { name: "sandbox_plot", selectorLabel: "Interactive Plot", cardLabel: "Interactive plot", icon: LineChart, defaultEnabled: true },
  { name: "diagram", selectorLabel: "Diagram", cardLabel: "Diagram", icon: Workflow, defaultEnabled: true },
  { name: "mindmap", selectorLabel: "Mind Map", cardLabel: "Mind map", icon: Network, defaultEnabled: false },
  { name: "latex_ocr", selectorLabel: "LaTeX OCR", cardLabel: "LaTeX OCR", icon: Sigma, defaultEnabled: false },
  { name: "workspace_agent", selectorLabel: "Workspace Agent", cardLabel: "Workspace agent", icon: Terminal, defaultEnabled: false },
  { name: "start_learn_session", selectorLabel: "Learn Session", cardLabel: "Learn session", icon: GraduationCap, defaultEnabled: true, hostOnly: true },
]

/** The tools a login may enable: host-only tools need host access. */
export function availableTools(hostAccess: boolean): readonly ToolMeta[] {
  return hostAccess ? TOOLS : TOOLS.filter((tool) => !tool.hostOnly)
}

type ToolDisplay = { icon: LucideIcon; label: string }

const RETIRED_MEMORY_DISPLAY: ToolDisplay = { icon: Brain, label: "Memory" }

/** Keyed for lookup by a saved call's name, which an older chat may no longer match. */
const TOOL_DISPLAY: Partial<Record<string, ToolDisplay>> = {
  ...Object.fromEntries(TOOLS.map((tool) => [tool.name, { icon: tool.icon, label: tool.cardLabel }])),
  ...Object.fromEntries(MEMORY_TOOL_NAMES.map((name) => [name, RETIRED_MEMORY_DISPLAY])),
}

/** Icon and card label of a saved call's tool. Unknown saved names keep the raw name and a neutral icon. */
export function toolDisplay(name: string): ToolDisplay {
  return TOOL_DISPLAY[name] ?? { icon: Wrench, label: name }
}
