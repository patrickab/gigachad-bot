// On-demand versions of the settings' larger views: prompt editor, model settings, store and machines.
// - Own module, like LazyAnnotatedPdfViewer: these open on demand, a static import would put them in the start page's bundle
// - The store's list of tabs loads together with its window, for the same reason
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

export const LazyMachinesWindow = dynamic(
  () => import("./MachinesWindow").then((m) => ({ default: m.MachinesWindow })),
  { ssr: false },
)
