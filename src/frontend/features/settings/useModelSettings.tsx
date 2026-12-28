// State of the model picker's "Manage models" view, and its save error line.
"use client"

import { useCallback, useRef, useState } from "react"
import { fetchPiCatalog, piCatalogResource } from "@/lib/client"
import type { ModelDefaults, ModelProvider, PiCatalog } from "@/lib/domain/types"
import { errorMessage } from "@/lib/utils"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useLoadWhile } from "@/hooks/useLoadWhile"

type SettingsTab = "providers" | "defaults"

/** The tab, draft defaults and Pi catalog survive closing the view. */
export function useModelSettings(onProvidersChange: (providers: ModelProvider[]) => Promise<void>, onDefaultsChange: (defaults: ModelDefaults) => Promise<void>) {
  const [configuring, setConfiguring] = useState(false)
  const [settingsTab, setSettingsTab] = useState<SettingsTab>("providers")
  const [error, setError] = useState<string | null>(null)
  const [draftDefaults, setDraftDefaults] = useState<ModelDefaults | null>(null)
  const [piCatalog, setPiCatalog] = useState<PiCatalog | null>(null)
  const pendingDefaults = useRef<ModelDefaults | null>(null)
  /** Leave the view and save edited default models. */
  const close = useCallback(() => {
    setConfiguring(false)
    const defaults = pendingDefaults.current
    pendingDefaults.current = null
    if (defaults) void onDefaultsChange(defaults).catch((reason) => setError(errorMessage(reason, "Could not save default models")))
  }, [onDefaultsChange])
  useEscapeLayer(() => setConfiguring(false), configuring)
  // Not on mount: genai-host is optional, so only an opened view probes it
  useLoadWhile(configuring && !piCatalog, fetchPiCatalog, setPiCatalog)

  /** Read Pi's models past the server's cache. */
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

export type ModelSettings = ReturnType<typeof useModelSettings>

export function ModelSettingsError({ error }: { error: string | null }) {
  return error && <p className="px-2 pb-1.5 text-xs text-danger">{error}</p>
}
