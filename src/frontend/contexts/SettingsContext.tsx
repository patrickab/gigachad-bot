// The app-wide settings: what new tabs start with, the Neovim editor setting and host access.
"use client"

import { createContext, useContext, useEffect, useMemo, type ReactNode } from "react"
import { backendConfigResource } from "@/lib/client"
import { loadUserSettings, useUserSetting, useUserSettingsReady } from "@/lib/settings/userSettings"
import { useRequiredContext } from "@/hooks/useRequiredContext"
import { useResource } from "@/hooks/useResource"
import { platform } from "@/lib/platform"

export interface TabConfig {
  selectedModel: string
  selectedPrompt: string | null
  reasoningEffort: string
  downscaleImages: boolean
  searchSystemInstructions: string
  searchDomain: string
  /** Null until the user settings and the offered tools are loaded. */
  tools: string[] | null
}

// The blank model is filled with the user's last used one: never name a model here
export const DEFAULT_TAB_CONFIG: TabConfig = {
  selectedModel: "",
  selectedPrompt: null,
  reasoningEffort: "medium",
  downscaleImages: true,
  searchSystemInstructions: "",
  searchDomain: "",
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
  /** This login may use host-only features such as the factory. */
  hostAccess: boolean
}

const SettingsContext = createContext<SettingsValue | null>(null)

export function useSettings(): SettingsValue {
  return useRequiredContext(SettingsContext, "useSettings must be used within SettingsProvider")
}

/** Unavailable outside a `SettingsProvider`. */
export function useNeovimSetting(): NeovimSetting {
  return useContext(SettingsContext)?.neovim ?? NEOVIM_UNAVAILABLE
}

/** Whether this login may use host-only features such as the factory; false outside a `SettingsProvider`. */
export function useHostAccess(): boolean {
  return useContext(SettingsContext)?.hostAccess ?? false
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
  const neovimAvailable = platform.hasFeature("neovim") && (config?.neovim_available ?? false)
  const hostAccess = config?.host_access ?? false
  const [neovimPreferred, setNeovimPreferred] = useUserSetting("neovim")
  useEffect(() => { void loadUserSettings().catch(() => {}) }, [])

  const neovim: NeovimSetting = {
    available: neovimAvailable,
    enabled: neovimAvailable && neovimPreferred,
    setPreferred: setNeovimPreferred,
  }

  return (
    <SettingsContext.Provider value={{ tabDefaults, ocrModel, neovim, hostAccess }}>
      {children}
    </SettingsContext.Provider>
  )
}
