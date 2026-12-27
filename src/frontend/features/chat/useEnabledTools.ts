// Which tools the model may call in a tab's chat: `config.tools` of the tab, the last choice saved per user for new chats.
// - A chat keeps the tools it started with: a toggle in one tab never changes another tab's chat
// - `config.tools` is null until the user settings and the offered tools are loaded; another chat in the tab resets it (TabManager's `showChat`)
// - Works with the offered tools (`chatToolsResource`, their looks in `tools.ts`), the tab context and the `enabled_tools` user setting
import { useCallback, useEffect, useMemo } from "react"
import { useTab } from "@/contexts/TabContext"
import { setUserSetting, useUserSetting, useUserSettingsReady, type UserSettings } from "@/lib/settings/userSettings"
import { useResourceState } from "@/hooks/useResource"
import { chatToolsResource } from "@/lib/client"
import { chatTools } from "@/features/chat/tools"

type Tools = ReturnType<typeof chatTools>
type SavedTools = NonNullable<UserSettings["enabled_tools"]>

interface EnabledToolsState {
  /** The tools the menu lists. */
  tools: Tools
  /** Tool names the model may call on the next send. */
  enabledTools: string[]
  toggleTool: (name: string) => void
  /** Web Search is enabled: gates its section in the settings menu. */
  searchEnabled: boolean
}

function defaultTools(tools: Tools): string[] {
  return tools.filter((tool) => tool.defaultEnabled).map((tool) => tool.name)
}

/**
 * The tools a chat starts with: the user's saved list, else the defaults. A default-on tool the list did not know
 * yet starts enabled, unless it follows one the user switched off; the next save records it as known, so a later opt-out sticks.
 */
function startingTools(tools: Tools, saved: SavedTools | null): string[] {
  if (!saved) return defaultTools(tools)
  const isOn = (name: string) => saved.enabled.includes(name)
  const isKnown = (name: string) => saved.known.includes(name)
  return tools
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
function toolsOfTab(tools: Tools, held: string[] | null): string[] | null {
  return held?.every((name) => tools.some((tool) => tool.name === name)) ? held : null
}

/** The offered tools, and whether the server has answered: a failed read settles on the known ones. */
function useOfferedTools(): { tools: Tools; isSettled: boolean; isRead: boolean } {
  const { value, error } = useResourceState("Chat tools", chatToolsResource)
  return useMemo(() => ({ tools: chatTools(value), isSettled: value !== undefined || Boolean(error), isRead: value !== undefined }), [value, error])
}

/** Keep in the enclosing tab the tools its chat starts with, once the saved choice is known. */
export function useSeedEnabledTools(): void {
  const { tab: { config }, updateConfig } = useTab()
  const [saved] = useUserSetting("enabled_tools")
  const { tools, isSettled, isRead } = useOfferedTools()
  const ready = useUserSettingsReady() && isSettled
  useEffect(() => {
    // Only a list the server answered tells that a tool the tab holds is gone
    const held = isRead ? toolsOfTab(tools, config.tools) : config.tools
    if (ready && !held) updateConfig({ tools: startingTools(tools, saved) })
  }, [ready, isRead, tools, config.tools, saved, updateConfig])
}

/** The enabled tools of the enclosing tab's chat, in the app's chrome of the tab in front's. */
export function useEnabledTools(): EnabledToolsState {
  const { tab: { config }, updateConfig } = useTab()
  const [saved] = useUserSetting("enabled_tools")
  const { tools } = useOfferedTools()
  const enabledTools = useMemo(() => toolsOfTab(tools, config.tools) ?? startingTools(tools, saved), [tools, config.tools, saved])
  // Tools are independent: enabling one must not disable another, because a chat can call a different tool on every turn.
  const toggleTool = useCallback((name: string) => {
    const enabled = enabledTools.includes(name) ? enabledTools.filter((tool) => tool !== name) : [...enabledTools, name]
    updateConfig({ tools: enabled })
    // `tools` lacks some while the server's list is not read: what was known, and switched on, stays so
    const names = tools.map((tool) => tool.name)
    const unlisted = (saved?.known ?? []).filter((known) => !names.includes(known))
    const unlistedOn = unlisted.filter((known) => saved?.enabled.includes(known) && !enabled.includes(known))
    // A tool this tab never started with is off without anybody's choice: it stays unknown, so new chats still get it
    const chosen = names.filter((tool) => tool === name || enabled.includes(tool) || saved?.known.includes(tool))
    setUserSetting("enabled_tools", { enabled: [...enabled, ...unlistedOn], known: [...chosen, ...unlisted] })
  }, [tools, enabledTools, saved, updateConfig])
  return useMemo(() => ({
    tools,
    enabledTools,
    toggleTool,
    searchEnabled: enabledTools.includes("web_search"),
  }), [tools, enabledTools, toggleTool])
}
