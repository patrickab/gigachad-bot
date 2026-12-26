// State of the model admin view, kept for the dropdown's lifetime, and its save error line.
"use client"

import { useCallback, useRef, useState } from "react"
import { fetchPiCatalog, piCatalogResource } from "@/lib/client"
import type { ModelDefaults, ModelProvider, PiCatalog } from "@/lib/domain/types"
import { errorMessage } from "@/lib/utils"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useLoadWhile } from "@/hooks/useLoadWhile"

type SettingsTab = "providers" | "defaults"

/** State of the model admin view, kept for the whole dropdown lifetime so the tab, draft defaults and Pi catalog survive closing it. */
export function useModelSettings(onProvidersChange: (providers: ModelProvider[]) => Promise<void>, onDefaultsChange: (defaults: ModelDefaults) => Promise<void>) {
  const [configuring, setConfiguring] = useState(false)
  const [settingsTab, setSettingsTab] = useState<SettingsTab>("providers")
  const [error, setError] = useState<string | null>(null)
  const [draftDefaults, setDraftDefaults] = useState<ModelDefaults | null>(null)
  const [piCatalog, setPiCatalog] = useState<PiCatalog | null>(null)
  // Default-model edits are buffered and flushed once on close, not saved per keystroke.
  const pendingDefaults = useRef<ModelDefaults | null>(null)
  /** Leave the admin view and flush buffered default-model edits. */
  const close = useCallback(() => {
    setConfiguring(false)
    const defaults = pendingDefaults.current
    pendingDefaults.current = null
    if (defaults) void onDefaultsChange(defaults).catch((reason) => setError(errorMessage(reason, "Could not save default models")))
  }, [onDefaultsChange])
  useEscapeLayer(() => setConfiguring(false), configuring)
  // Loaded when the settings panel opens, not on mount: genai-host is optional, so
  // probing its gateway for every chat view would cost a request nobody asked
  // for. A failed probe stays null and simply hides the section.
  useLoadWhile(configuring && !piCatalog, fetchPiCatalog, setPiCatalog)

  /** Read Pi's models past the server's cache, after a sign-in or sign-out changed what they are. */
  const refreshPiCatalog = async () => {
    try {
      const catalog = await fetchPiCatalog(true)
      setPiCatalog(catalog)
      piCatalogResource.set(catalog)
    } catch (reason) { setError(errorMessage(reason, "Could not read the models from Pi")) }
  }

  const persist = async (next: ModelProvider[]) => {
    setError(null)
    try { await onProvidersChange(next); return true } catch (reason) { setError(errorMessage(reason, "Could not save providers")); return false }
  }
  const updateDefaults = (defaults: ModelDefaults) => { setDraftDefaults(defaults); pendingDefaults.current = defaults }

  return { configuring, setConfiguring, settingsTab, setSettingsTab, error, setError, draftDefaults, piCatalog, refreshPiCatalog, persist, updateDefaults, close }
}

/** Admin view state shared by the dropdown (open/close, error line) and the panel. */
export type ModelSettings = ReturnType<typeof useModelSettings>

/** Save error line shown under the selector and the admin view. */
export function ModelSettingsError({ error }: { error: string | null }) {
  return error && <p className="px-2 pb-1.5 text-xs text-danger">{error}</p>
}
