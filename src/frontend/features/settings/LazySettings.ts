// Loads the settings' larger views on demand, which keeps them out of the start page's bundle.
"use client"

import { createElement } from "react"
import dynamic from "next/dynamic"

export const LazyPromptEditor = dynamic(
  () => import("./PromptEditor").then((m) => ({ default: m.PromptEditor })),
  { ssr: false },
)

export const LazyModelSettingsPanel = dynamic(
  () => import("./ModelSettingsPanel").then((m) => ({ default: m.ModelSettingsPanel })),
  { ssr: false },
)

export const LazyStoreWindow = dynamic(
  async () => {
    const [{ StoreWindow }, { STORE_TABS }] = await Promise.all([import("@/features/store/StoreWindow"), import("@/features/store/storeTabs")])
    return { default: function Store({ onClose }: { onClose: () => void }) { return createElement(StoreWindow, { tabs: STORE_TABS, onClose }) } }
  },
  { ssr: false },
)

export const LazyVaultAccessWindow = dynamic(
  () => import("./VaultAccessWindow").then((m) => ({ default: m.VaultAccessWindow })),
  { ssr: false },
)

export const LazyMachinesWindow = dynamic(
  () => import("./MachinesWindow").then((m) => ({ default: m.MachinesWindow })),
  { ssr: false },
)
