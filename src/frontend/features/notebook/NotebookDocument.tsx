// Mounts the notebook editor, loaded on demand, and keeps it through a rename of the file.
"use client"

import dynamic from "next/dynamic"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import type { NotebookTextStore } from "./notebookTextStore"
import type { EditorPath } from "@/hooks/useEditorPath"

// The notebook libraries touch `document` while they load
const NotebookEditor = dynamic(() => import("./NotebookEditor").then((module) => module.NotebookEditor), { ssr: false, loading: () => <LoadingPlaceholder /> })

/** The editor of the notebook `editor` (from `useEditorPath`), a fresh one for another file. It is bound into `textStore` while loaded. */
export function NotebookDocument({ editor, tabId, textStore }: { editor: EditorPath; tabId: string; textStore: NotebookTextStore }) {
  return <NotebookEditor key={`${tabId}:${editor.generation}`} path={editor.path} textStore={textStore} />
}
