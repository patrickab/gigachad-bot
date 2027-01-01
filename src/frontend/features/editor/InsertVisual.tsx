// The picker of saved plots and diagrams to insert into the edited text: those of its project and the global ones,
// without a project those of all projects.
"use client"

import { useState } from "react"
import { ChartLine } from "lucide-react"
import { CommandPicker, type PickerGroup } from "@/components/ui/CommandPicker"
import { isDiagramPath, isPlotPath, visualTitle } from "@/components/content/visualFiles"
import { cn } from "@/lib/utils"
import { useQuietResource } from "@/hooks/useResource"
import { allDocumentsResource, loadFileViewerText, notesResource, projectDocumentsResource } from "@/lib/client"
import type { ProjectDocument } from "@/lib/domain/projects"

const NO_DOCUMENTS: ProjectDocument[] = []

interface InsertVisualProps {
  /** The project of the edited text, null for one outside any. */
  projectSlug: string | null
  // Both take a while: check afterwards that the edited text is still the one shown
  onPlot: (path: string) => Promise<void>
  onDiagram: (path: string) => Promise<void>
  onError: (cause: unknown) => void
  isIconOnly?: boolean
}

/** The diagram's fence alone, without the heading a Mermaid document starts with. */
export function fenceOf(markdown: string): string {
  return /^(`{3,})(?:mermaid|markmap)[\s\S]*?^\1[ \t]*$/m.exec(markdown)?.[0] ?? markdown.trim()
}

export async function loadDiagram(path: string): Promise<string> {
  return fenceOf(await loadFileViewerText(path))
}

export function InsertVisual({ projectSlug, onPlot, onDiagram, onError, isIconOnly = false }: InsertVisualProps) {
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
      <span className={cn("truncate", isIconOnly && "sr-only")}>{isInserting ? "Inserting…" : "Insert"}</span>
    </>}
    triggerClassName={isIconOnly ? "px-1.5" : "px-2.5"}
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
