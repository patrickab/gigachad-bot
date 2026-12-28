// Copy and Save of a visual a model made: a plot, a Mermaid diagram or a mind map.
// - Shown only below `VisualOutputs`, so on what a chat or thread holds: a saved visual is a document already
// - Nothing is stored before the user saves it: under a name, in the tab's project or among the loose notes ("Global")
// - A saved visual is a document of its own (`createDocument`), so it outlives its chat and the canvas's add menu lists it
"use client"

import { createContext, useContext, useState, type FormEvent, type ReactNode } from "react"
import { COPY_ICONS, useActionFeedback } from "@gigachad/chat-ui/useActionFeedback"
import { Bookmark } from "lucide-react"
import type { DIAGRAM_EXTENSION, PLOT_EXTENSION } from "@/components/content/visualFiles"
import { ErrorText } from "@/components/ui/ErrorText"
import { useMenuPopover } from "@/components/ui/MenuPopover"
import { useTabValue } from "@/contexts/TabContext"
import { ApiError, createDocument } from "@/lib/client"
import { cn, errorMessage } from "@/lib/utils"

const HTTP_CONFLICT = 409
const COPY_LABELS = { idle: "Copy", succeeded: "Copied", failed: "Copy failed" }
export const VISUAL_BUTTON = "rounded p-1.5 text-ink-subtle transition-colors hover:bg-hover hover:text-ink"
/** Added to `VISUAL_BUTTON` while the button's last action shows as failed. */
export const FAILED_BUTTON = "text-danger hover:text-danger"

export interface Visual {
  /** Proposed name, without extension. */
  name: string
  extension: typeof PLOT_EXTENSION | typeof DIAGRAM_EXTENSION
  content: () => string
  /** Rejects when the visual did not reach the clipboard. */
  copy: () => Promise<void>
}

const OutputsContext = createContext(false)

/** Marks `children` as the output of a chat or thread, whose visuals can be saved. */
export function VisualOutputs({ children }: { children: ReactNode }) {
  return <OutputsContext.Provider value={true}>{children}</OutputsContext.Provider>
}

/** Whether visuals here can be saved, see the module comment. */
export const useIsVisualOutput = (): boolean => useContext(OutputsContext)

/** `name` as a file name: no path separators, no leading dots. */
export function visualFileName(name: string, extension: Visual["extension"]): string {
  const stem = name.replace(/[/\\\u0000-\u001f]+/g, " ").replace(/\s+/g, " ").trim().replace(/^\.+/, "")
  return stem && stem + extension
}

export function VisualActions({ visual }: { visual: Visual }) {
  const isOutput = useIsVisualOutput()
  const { outcome, run } = useActionFeedback()
  if (!isOutput) return null
  const CopyIcon = COPY_ICONS[outcome]
  const hasFailed = outcome === "failed"
  return (
    <>
      <button type="button" aria-label={COPY_LABELS[outcome]} onClick={() => run(visual.copy)} className={cn(VISUAL_BUTTON, hasFailed && FAILED_BUTTON)}>
        <CopyIcon className="h-3.5 w-3.5" aria-hidden="true" />
      </button>
      <ErrorText className="sr-only">{hasFailed && "Could not copy"}</ErrorText>
      <SaveVisual visual={visual} />
    </>
  )
}

function SaveVisual({ visual }: { visual: Visual }) {
  const projectSlug = useTabValue()?.tab.projectSlug ?? null
  const { ref, open, toggle, close } = useMenuPopover()
  const [name, setName] = useState(visual.name)
  const [isGlobal, setIsGlobal] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [isSaving, setIsSaving] = useState(false)
  const [isSaved, setIsSaved] = useState(false)
  const fileName = visualFileName(name, visual.extension)

  const save = async (event: FormEvent) => {
    event.preventDefault()
    if (!fileName || isSaving) return
    setIsSaving(true)
    setError(null)
    try {
      await createDocument(isGlobal ? "" : projectSlug ?? "", fileName, visual.content())
      setIsSaved(true)
      close()
    } catch (cause) {
      const isTaken = cause instanceof ApiError && cause.status === HTTP_CONFLICT
      setError(isTaken ? "This name is taken" : errorMessage(cause, "Could not save"))
    } finally {
      setIsSaving(false)
    }
  }
  const openForm = () => {
    if (!open) setName(visual.name)
    setError(null)
    toggle()
  }

  return (
    <div ref={ref} className="relative">
      <button type="button" aria-label={isSaved ? "Saved, save again" : "Save"} aria-expanded={open} onClick={openForm} className={VISUAL_BUTTON}>
        <Bookmark className={cn("h-3.5 w-3.5", isSaved && "fill-current")} aria-hidden="true" />
      </button>
      {open && (
        <form onSubmit={(event) => void save(event)} className="absolute right-0 top-full z-20 mt-1 w-60 rounded-lg border border-divider bg-surface p-2 text-xs shadow-[var(--shadow-lg)]">
          <input autoFocus aria-label="Name" value={name} onChange={(event) => setName(event.target.value)} onFocus={(event) => event.target.select()}
            className="w-full rounded-md bg-paper px-2 py-1.5 text-ink outline-none" />
          <div className="mt-2 flex items-center gap-1">
            {projectSlug && [false, true].map((global) => (
              <button key={String(global)} type="button" aria-pressed={isGlobal === global} onClick={() => setIsGlobal(global)}
                className={cn("rounded-md px-2 py-1 text-ink-muted hover:text-ink", isGlobal === global && "bg-hover text-ink")}>
                {global ? "Global" : "Project"}
              </button>
            ))}
            <button type="submit" disabled={!fileName || isSaving} className="button-primary ml-auto rounded-md px-2.5 py-1 disabled:opacity-40">Save</button>
          </div>
          <ErrorText className="mt-1 px-1">{error}</ErrorText>
        </form>
      )}
    </div>
  )
}
