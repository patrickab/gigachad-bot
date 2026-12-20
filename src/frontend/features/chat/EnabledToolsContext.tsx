"use client"

import { createContext, useEffect, useMemo, useState, type ReactNode } from "react"
import { useHostAccess } from "@/contexts/SettingsContext"
import { useTab } from "@/contexts/TabContext"
import { useRequiredContext } from "@/hooks/useRequiredContext"
import { setUserSetting, useUserSetting, useUserSettingsReady, type UserSettings } from "@/lib/settings/userSettings"
import { availableTools, TOOLS } from "@/features/chat/tools"
import type { ToolName } from "@/lib/domain/types"

type EnabledTools = NonNullable<UserSettings["enabled_tools"]>

interface EnabledToolsState {
  /** Tool names the model may call on the next send, among the tools this login may enable. */
  enabledTools: ToolName[]
  toggleTool: (name: ToolName) => void
  /** Deep research gates its own settings in the options menu. */
  researchEnabled: boolean
}

/** The chat a tab shows: a tab's choice lasts while it shows that chat. */
interface TabChat { id: string; chatId: string }
type Choices = ReadonlyMap<string, TabChat & { tools: ToolName[] }>

/** The tools of every tab's chat: its own choice, else the saved one. */
interface EnabledToolsStore {
  enabledFor: (tab: TabChat) => ToolName[]
  toggle: (tab: TabChat, name: ToolName) => void
  /** Keeps the tools a tab's chat starts with, so a choice saved by another tab does not change them. */
  pin: (tab: TabChat) => void
}

const EnabledToolsContext = createContext<EnabledToolsStore | null>(null)

/** The enabled tools of the enclosing tab's chat, in the app's chrome of the tab in front's: a toggle stays in its chat. */
export function useEnabledTools(): EnabledToolsState {
  const { enabledFor, toggle, pin } = useRequiredContext(EnabledToolsContext, "useEnabledTools must be used within EnabledToolsProvider")
  const { tab: { id, chatId } } = useTab()
  useEffect(() => pin({ id, chatId }), [pin, id, chatId])
  return useMemo<EnabledToolsState>(() => {
    const enabledTools = enabledFor({ id, chatId })
    return { enabledTools, toggleTool: (name) => toggle({ id, chatId }, name), researchEnabled: enabledTools.includes("deep_research") }
  }, [enabledFor, toggle, id, chatId])
}

function defaultTools(): ToolName[] {
  return TOOLS.filter((tool) => tool.defaultEnabled).map((tool) => tool.name)
}

/**
 * The tools a chat starts with: the user's saved list, else the defaults. A default-on tool the list did not know
 * yet starts enabled; the next save records it as known, so a later opt-out sticks.
 */
function startingTools(saved: EnabledTools | null): ToolName[] {
  if (!saved) return defaultTools()
  return TOOLS
    .filter((tool) => saved.enabled.includes(tool.name) || (tool.defaultEnabled && !saved.known.includes(tool.name)))
    .map((tool) => tool.name)
}

export function EnabledToolsProvider({ children }: { children: ReactNode }) {
  // The per-user `enabled_tools` setting: a chat starts from the last choice saved, then keeps what it started with.
  const [saved] = useUserSetting("enabled_tools")
  const ready = useUserSettingsReady()
  // `byTab` holds each tab's own choice, `started` the tools a tab's chat started with until it chooses.
  // A chat seen before the saved choice loaded started from the defaults: `started` of that time is set aside once it loads.
  const [chosen, setChosen] = useState<{ byTab: Choices; started: Choices; startedReady: boolean; last: ToolName[] | null }>(
    { byTab: new Map(), started: new Map(), startedReady: ready, last: null },
  )

  // The choice is kept as made, a login only ever sends the tools it may be offered.
  const hostAccess = useHostAccess()

  useEffect(() => {
    if (chosen.last) setUserSetting("enabled_tools", { enabled: chosen.last, known: TOOLS.map((tool) => tool.name) })
  }, [chosen.last])

  const value = useMemo<EnabledToolsStore>(() => {
    const available = new Set(availableTools(hostAccess).map((tool) => tool.name))
    const startedOf = (state: typeof chosen): Choices => state.startedReady === ready ? state.started : new Map()
    const choiceOf = (state: typeof chosen, tab: TabChat) => {
      const choice = state.byTab.get(tab.id)?.chatId === tab.chatId ? state.byTab.get(tab.id) : startedOf(state).get(tab.id)
      return choice?.chatId === tab.chatId ? choice.tools : startingTools(saved)
    }
    return {
      enabledFor: (tab) => choiceOf(chosen, tab).filter((name) => available.has(name)),
      pin: (tab) => setChosen((state) => {
        const started = startedOf(state)
        if (state.byTab.get(tab.id)?.chatId === tab.chatId || started.get(tab.id)?.chatId === tab.chatId) return state
        return { ...state, started: new Map(started).set(tab.id, { ...tab, tools: startingTools(saved) }), startedReady: ready }
      }),
      // Tools are independent: enabling one must not disable another, because a chat can call a different tool on every turn.
      toggle: (tab, name) => setChosen((state) => {
        const current = choiceOf(state, tab)
        const tools = current.includes(name) ? current.filter((t) => t !== name) : [...current, name]
        return { ...state, byTab: new Map(state.byTab).set(tab.id, { ...tab, tools }), last: tools }
      }),
    }
  }, [chosen, saved, ready, hostAccess])

  return (
    <EnabledToolsContext.Provider value={value}>
      {children}
    </EnabledToolsContext.Provider>
  )
}
