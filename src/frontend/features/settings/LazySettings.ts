// The windows the settings menu opens and the model settings, each loaded on demand, outside the start page's bundle.
"use client"

import { createElement, type ComponentType } from "react"
import dynamic from "next/dynamic"
import { KeyRound, Network, Store, type LucideIcon } from "lucide-react"

/** A window the settings menu opens over the app. */
export interface SettingsWindow {
  Window: ComponentType<{ onClose: () => void }>
}

interface SettingsPlace extends SettingsWindow {
  label: string
  icon: LucideIcon
}

export const LazyModelSettingsPanel = dynamic(
  () => import("./ModelSettingsPanel").then((m) => ({ default: m.ModelSettingsPanel })),
  { ssr: false },
)

export const PROMPT_EDITOR_WINDOW: SettingsWindow = {
  Window: dynamic(
    () => import("./PromptEditor").then((m) => ({ default: m.PromptEditor })),
    { ssr: false },
  ),
}

/** The windows with a row of their own in the menu, for logins with host access. */
export const SETTINGS_PLACES: readonly SettingsPlace[] = [
  {
    label: "Store",
    icon: Store,
    Window: dynamic(
      async () => {
        const [{ StoreWindow }, { STORE_TABS }] = await Promise.all([import("@/features/store/StoreWindow"), import("@/features/store/storeTabs")])
        return { default: function Store({ onClose }: { onClose: () => void }) { return createElement(StoreWindow, { tabs: STORE_TABS, onClose }) } }
      },
      { ssr: false },
    ),
  },
  {
    label: "gigachad network",
    icon: Network,
    Window: dynamic(
      () => import("./MachinesWindow").then((m) => ({ default: m.MachinesWindow })),
      { ssr: false },
    ),
  },
  {
    label: "Passkeys and secrets",
    icon: KeyRound,
    Window: dynamic(
      () => import("./VaultAccessWindow").then((m) => ({ default: m.VaultAccessWindow })),
      { ssr: false },
    ),
  },
]
