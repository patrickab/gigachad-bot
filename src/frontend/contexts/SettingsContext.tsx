// App-wide settings from the backend config: tab defaults, the Neovim editor setting, host access; loads the per-user settings.
// - Neovim is available only where the platform hosts it (`platform.hasFeature`) and the backend runs it (`neovim_available`)
// - The hooks other than `useSettings` fall back to "unavailable" outside a `SettingsProvider`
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
  researchFastModel: string
  researchSmartModel: string
  researchStrategicModel: string
  researchDepth: number
  researchBreadth: number
  researchReasoning: string
  researchReportType: string
  searchSystemInstructions: string
  searchDomain: string
}

// Selected model starts blank and is seeded from the user's most recently used model (`last_model`)
// by `SettingsProvider`. Never hardcode a model name here.
export const DEFAULT_TAB_CONFIG: TabConfig = {
  selectedModel: "",
  selectedPrompt: null,
  reasoningEffort: "medium",
  downscaleImages: true,
  researchFastModel: "",
  researchSmartModel: "",
  researchStrategicModel: "",
  researchDepth: 2,
  researchBreadth: 4,
  researchReasoning: "medium",
  researchReportType: "deep",
  searchSystemInstructions: "",
  searchDomain: "",
}

export interface NeovimSetting {
  /** The platform hosts Neovim and the backend runs it for this user: allow-listed, `nvim` installed, config present. */
  available: boolean
  /** Edit text documents in Neovim: chosen by the user and available. */
  enabled: boolean
  setPreferred: (preferred: boolean) => void
}

const NEOVIM_UNAVAILABLE: NeovimSetting = { available: false, enabled: false, setPreferred: () => {} }

interface SettingsValue {
  /** Config every new tab starts from. */
  tabDefaults: TabConfig
  ocrModel: string
  neovim: NeovimSetting
  /** LearnHarness's address for the learn frame, null until the backend config loaded and for logins without host access. */
  learnharnessUrl: string | null
  /** This login may use host-only features such as the factory. */
  hostAccess: boolean
}

const SettingsContext = createContext<SettingsValue | null>(null)

export function useSettings(): SettingsValue {
  return useRequiredContext(SettingsContext, "useSettings must be used within SettingsProvider")
}

/** Neovim editor setting, unavailable outside a `SettingsProvider`. */
export function useNeovimSetting(): NeovimSetting {
  return useContext(SettingsContext)?.neovim ?? NEOVIM_UNAVAILABLE
}

/** Whether this login has host access, false outside a `SettingsProvider`. */
export function useHostAccess(): boolean {
  return useContext(SettingsContext)?.hostAccess ?? false
}

/** The user's animated background setting, null until a value is known (first visit of a browser, before the load answers). */
export function useAnimatedBackground(): boolean | null {
  const [animated] = useUserSetting("animated_background")
  return useUserSettingsReady() ? animated : null
}

/** Owns the defaults new tabs inherit, derived from the shared backend config. */
export function SettingsProvider({ children }: { children: ReactNode }) {
  const config = useResource("Settings", backendConfigResource)
  const [lastModel] = useUserSetting("last_model")
  const defaultModel = lastModel ?? ""
  const tabDefaults = useMemo(() => ({ ...DEFAULT_TAB_CONFIG, selectedModel: defaultModel }), [defaultModel])
  const ocrModel = config?.vision_model ?? ""
  const neovimAvailable = platform.hasFeature("neovim") && (config?.neovim_available ?? false)
  const learnharnessUrl = config?.learnharness_url ?? null
  const hostAccess = config?.host_access ?? false
  const [neovimPreferred, setNeovimPreferred] = useUserSetting("neovim")
  useEffect(() => { void loadUserSettings().catch(() => {}) }, [])

  const neovim: NeovimSetting = {
    available: neovimAvailable,
    enabled: neovimAvailable && neovimPreferred,
    setPreferred: setNeovimPreferred,
  }

  return (
    <SettingsContext.Provider value={{ tabDefaults, ocrModel, neovim, learnharnessUrl, hostAccess }}>
      {children}
    </SettingsContext.Provider>
  )
}
