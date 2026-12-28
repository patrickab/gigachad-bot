// The picker that puts a saved visual (`VisualActions.tsx`) into the text being edited: a plot as a still image, a diagram or mind map as its Markdown or, in LaTeX, as an image.
// - Offers the visuals of the text's project and the global ones; without a project those of all projects
// - The host loads or stores the visual and inserts it. Both take a while: it checks afterwards that its text is still the one shown
// - One insertion at a time: the control is disabled while one runs
"use client"

import { useState } from "react"
import { ChartLine } from "lucide-react"
import { CommandPicker, type PickerGroup } from "@/components/ui/CommandPicker"
import { isDiagramPath, isPlotPath, visualTitle } from "@/components/content/visualFiles"
import { useQuietResource } from "@/hooks/useResource"
import { allDocumentsResource, loadFileViewerText, notesResource, projectDocumentsResource } from "@/lib/client"
import type { ProjectDocument } from "@/lib/domain/projects"

const NO_DOCUMENTS: ProjectDocument[] = []

interface InsertVisualProps {
  /** The project of the edited text, null for one outside any. */
  projectSlug: string | null
  /** Stores the plot at `path` as an image and inserts it. */
  onPlot: (path: string) => Promise<void>
  /** Inserts the diagram at `path` (`loadDiagram`). */
  onDiagram: (path: string) => Promise<void>
  onError: (cause: unknown) => void
}

/** A saved diagram's fence, without the heading a Mermaid document starts with. */
export function fenceOf(markdown: string): string {
  return /^(`{3,})(?:mermaid|markmap)[\s\S]*?^\1[ \t]*$/m.exec(markdown)?.[0] ?? markdown.trim()
}

/** The Markdown of the saved diagram at `path`. */
export async function loadDiagram(path: string): Promise<string> {
  return fenceOf(await loadFileViewerText(path))
}

export function InsertVisual({ projectSlug, onPlot, onDiagram, onError }: InsertVisualProps) {
  const listedInProject = useQuietResource(projectSlug ? projectDocumentsResource(projectSlug) : allDocumentsResource)
  const listedGlobal = useQuietResource(notesResource)
  const inProject = listedInProject ?? NO_DOCUMENTS
  const global = listedGlobal ?? NO_DOCUMENTS
  const [isInserting, setIsInserting] = useState(false)
  const isOffered = ({ path }: ProjectDocument) => isPlotPath(path) || isDiagramPath(path)
  const groups: PickerGroup<ProjectDocument>[] = [
    { key: "project", label: projectSlug ? "Project" : "Projects", items: inProject.filter(isOffered) },
    { key: "global", label: "Global", items: global.filter(isOffered) },
  ]

  const insert = async (path: string) => {
    setIsInserting(true)
    try {
      await (isPlotPath(path) ? onPlot : onDiagram)(path)
    } catch (cause) {
      onError(cause)
    } finally {
      setIsInserting(false)
    }
  }

  return <CommandPicker<ProjectDocument>
    triggerLabel="Insert plot or diagram"
    triggerContent={<>
      <ChartLine className="h-3.5 w-3.5 shrink-0" />
      <span className="truncate">{isInserting ? "Inserting…" : "Insert"}</span>
    </>}
    triggerClassName="px-2.5"
    disabled={isInserting}
    label="Saved plots and diagrams"
    kind="visuals"
    rowState={listedInProject === undefined || listedGlobal === undefined ? "loading" : "complete"}
    groups={groups}
    itemKey={({ path }) => path}
    searchPlaceholder="Search saved plots…"
    searchText={({ name }) => name}
    emptyText="Nothing saved yet: press Save on a plot or diagram in a chat"
    renderItem={({ name, path }) => <span className="flex min-w-0 flex-1 items-baseline gap-2">
      <span className="truncate leading-5">{visualTitle(name)}</span>
      <span className="shrink-0 text-[10px] text-ink-faint">{isPlotPath(path) ? "Plot" : "Diagram"}</span>
    </span>}
    onPick={({ path }) => { void insert(path); return true }}
    placement="below"
    panelClassName="w-72"
  />
}
