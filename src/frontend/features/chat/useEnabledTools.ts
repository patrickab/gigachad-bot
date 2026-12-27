// Which tools the model may call in a tab's chat: `config.tools` of the tab, the last choice saved per user for new chats.
// - A chat keeps the tools it started with: a toggle in one tab never changes another tab's chat
// - `config.tools` is null until the user settings are loaded; another chat in the tab resets it (TabManager's `showChat`)
// - Works with the tool table (`tools.ts`), the tab context and the `enabled_tools` user setting
import { useCallback, useEffect, useMemo } from "react"
import { useTab } from "@/contexts/TabContext"
import { setUserSetting, useUserSetting, useUserSettingsReady, type UserSettings } from "@/lib/settings/userSettings"
import { TOOLS } from "@/features/chat/tools"
import type { ToolName } from "@/lib/domain/types"

type SavedTools = NonNullable<UserSettings["enabled_tools"]>

interface EnabledToolsState {
  /** Tool names the model may call on the next send. */
  enabledTools: ToolName[]
  toggleTool: (name: ToolName) => void
  /** Web Search is enabled: gates its section in the settings menu. */
  searchEnabled: boolean
}

function defaultTools(): ToolName[] {
  return TOOLS.filter((tool) => tool.defaultEnabled).map((tool) => tool.name)
}

/**
 * The tools a chat starts with: the user's saved list, else the defaults. A default-on tool the list did not know
 * yet starts enabled, unless it follows one the user switched off; the next save records it as known, so a later opt-out sticks.
 */
function startingTools(saved: SavedTools | null): ToolName[] {
  if (!saved) return defaultTools()
  const isOn = (name: string) => saved.enabled.includes(name)
  const isKnown = (name: string) => saved.known.includes(name)
  return TOOLS
    .filter((tool) => {
      if (isKnown(tool.name)) return isOn(tool.name)
      return tool.follows && isKnown(tool.follows) ? isOn(tool.follows) : tool.defaultEnabled
    })
    .map((tool) => tool.name)
}

/**
 * The tools a tab holds, null when it holds none yet. An open tab outlives an update: a list naming a tool no longer offered
 * is of an older build and counts as none, else every tool new since then would show as switched off.
 */
function toolsOfTab(tools: ToolName[] | null): ToolName[] | null {
  return tools?.every((name) => TOOLS.some((tool) => tool.name === name)) ? tools : null
}

/** Keep in the enclosing tab the tools its chat starts with, once the saved choice is known. */
export function useSeedEnabledTools(): void {
  const { tab: { config }, updateConfig } = useTab()
  const [saved] = useUserSetting("enabled_tools")
  const ready = useUserSettingsReady()
  useEffect(() => {
    if (ready && !toolsOfTab(config.tools)) updateConfig({ tools: startingTools(saved) })
  }, [ready, config.tools, saved, updateConfig])
}

/** The enabled tools of the enclosing tab's chat, in the app's chrome of the tab in front's. */
export function useEnabledTools(): EnabledToolsState {
  const { tab: { config }, updateConfig } = useTab()
  const [saved] = useUserSetting("enabled_tools")
  const enabledTools = useMemo(() => toolsOfTab(config.tools) ?? startingTools(saved), [config.tools, saved])
  // Tools are independent: enabling one must not disable another, because a chat can call a different tool on every turn.
  const toggleTool = useCallback((name: ToolName) => {
    const tools = enabledTools.includes(name) ? enabledTools.filter((tool) => tool !== name) : [...enabledTools, name]
    updateConfig({ tools })
    setUserSetting("enabled_tools", { enabled: tools, known: TOOLS.map((tool) => tool.name) })
  }, [enabledTools, updateConfig])
  return useMemo(() => ({
    enabledTools,
    toggleTool,
    searchEnabled: enabledTools.includes("web_search"),
  }), [enabledTools, toggleTool])
}
