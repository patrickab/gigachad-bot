"use client"

import dynamic from "next/dynamic"

// Own module, like LazyAnnotatedPdfViewer: a static import would put the workbench kinds and the file chat in the start page's bundle.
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
