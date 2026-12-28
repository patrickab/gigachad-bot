// Loads the workbench kinds and the file chat on demand, to keep them out of the start page's bundle.
"use client"

import dynamic from "next/dynamic"

export const LazyMarkdownWorkbench = dynamic(
  () => import("./MarkdownWorkbench").then((m) => ({ default: m.MarkdownWorkbench })),
  { ssr: false },
)

export const LazyNotebookWorkbench = dynamic(
  () => import("./NotebookWorkbench").then((m) => ({ default: m.NotebookWorkbench })),
  { ssr: false },
)

export const LazyFileChat = dynamic(
  () => import("./FileChat").then((m) => ({ default: m.FileChat })),
  { ssr: false },
)
