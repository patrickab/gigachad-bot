"use client"

import dynamic from "next/dynamic"

// Own module, like LazyAnnotatedPdfViewer: these open on demand, a static import would put them in the start page's bundle.
export const LazyPromptEditor = dynamic(
  () => import("./PromptEditor").then((m) => ({ default: m.PromptEditor })),
  { ssr: false },
)

export const LazyModelSettingsPanel = dynamic(
  () => import("./ModelSettingsPanel").then((m) => ({ default: m.ModelSettingsPanel })),
  { ssr: false },
)

export const LazyPiPackageGallery = dynamic(
  () => import("./PiPackageGallery").then((m) => ({ default: m.PiPackageGallery })),
  { ssr: false },
)

export const LazyMachinesWindow = dynamic(
  () => import("./MachinesWindow").then((m) => ({ default: m.MachinesWindow })),
  { ssr: false },
)
