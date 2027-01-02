// The app-wide settings: what new tabs start with, the Neovim editor setting and host access.
"use client"

import { createContext, useContext, useEffect, useMemo, type ReactNode } from "react"
import { backendConfigResource } from "@/lib/client"
import { loadUserSettings, useUserSetting, useUserSettingsReady } from "@/lib/settings/userSettings"
import { useRequiredContext } from "@/hooks/useRequiredContext"
import { useQuietResource, useResource } from "@/hooks/useResource"

export interface TabConfig {
  selectedModel: string
  selectedPrompt: string | null
  reasoningEffort: string
  /** Null until the user settings and the offered tools are loaded. */
  tools: string[] | null
}

// The blank model is filled with the user's last used one: never name a model here
export const DEFAULT_TAB_CONFIG: TabConfig = {
  selectedModel: "",
  selectedPrompt: null,
  reasoningEffort: "medium",
  tools: null,
}

export interface NeovimSetting {
  available: boolean
  /** Text documents are edited in Neovim: chosen by the user and available. */
  enabled: boolean
  setPreferred: (preferred: boolean) => void
}

const NEOVIM_UNAVAILABLE: NeovimSetting = { available: false, enabled: false, setPreferred: () => {} }

interface SettingsValue {
  tabDefaults: TabConfig
  ocrModel: string
  neovim: NeovimSetting
}

const SettingsContext = createContext<SettingsValue | null>(null)

export function useSettings(): SettingsValue {
  return useRequiredContext(SettingsContext, "useSettings must be used within SettingsProvider")
}

/** Unavailable outside a `SettingsProvider`. */
export function useNeovimSetting(): NeovimSetting {
  return useContext(SettingsContext)?.neovim ?? NEOVIM_UNAVAILABLE
}

/** Whether this login may use host-only features such as the factory; undefined until the backend config is loaded. */
function useHostAccessAnswer(): boolean | undefined {
  return useQuietResource(backendConfigResource, false)?.host_access
}

/** False until the backend config says otherwise. */
export function useHostAccess(): boolean {
  return useHostAccessAnswer() ?? false
}

/** For views that show host-only parts until the backend config refuses them, so that these do not appear late. */
export function useIsHostAccessDenied(): boolean {
  return useHostAccessAnswer() === false
}

/** Null while the setting is not yet known. */
export function useAnimatedBackground(): boolean | null {
  const [animated] = useUserSetting("animated_background")
  return useUserSettingsReady() ? animated : null
}

export function SettingsProvider({ children }: { children: ReactNode }) {
  const config = useResource("Settings", backendConfigResource)
  const [lastModel] = useUserSetting("last_model")
  const defaultModel = lastModel ?? ""
  const tabDefaults = useMemo(() => ({ ...DEFAULT_TAB_CONFIG, selectedModel: defaultModel }), [defaultModel])
  const ocrModel = config?.vision_model ?? ""
  const neovimAvailable = config?.neovim_available ?? false
  const [neovimPreferred, setNeovimPreferred] = useUserSetting("neovim")
  useEffect(() => { void loadUserSettings().catch(() => {}) }, [])

  const neovim: NeovimSetting = {
    available: neovimAvailable,
    enabled: neovimAvailable && neovimPreferred,
    setPreferred: setNeovimPreferred,
  }

  return (
    <SettingsContext.Provider value={{ tabDefaults, ocrModel, neovim }}>
      {children}
    </SettingsContext.Provider>
  )
}
