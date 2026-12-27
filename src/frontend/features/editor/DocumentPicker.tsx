// The document picker of a chat: the project's or all documents in the `FileViewer`, recorded as `picker_documents`.
// - Left arrow switches from the project to all documents, where a row can be added to the project
"use client"

import { useCallback, useMemo, useState } from "react"
import { Plus, Layers, FolderOpen } from "lucide-react"
import type { ProjectDocument } from "@/lib/domain/projects"
import { FileViewer } from "@/features/editor/FileViewer"
import { baseName } from "@/lib/paths"

type Scope = "project" | "global"

interface DocumentPickerProps {
  projectSlug: string | null
  projectDocuments: ProjectDocument[]
  allDocuments: ProjectDocument[]
  onAttach: (path: string) => void
  onAddToProject?: (path: string) => void
  onClose: () => void
}

/** Searchable document list scoped to the project or all documents. Left arrow toggles scope. */
export function DocumentPicker({
  projectSlug,
  projectDocuments,
  allDocuments,
  onAttach,
  onAddToProject,
  onClose,
}: DocumentPickerProps) {
  const [scope, setScope] = useState<Scope>(projectSlug ? "project" : "global")

  const docs = scope === "project" ? projectDocuments : allDocuments
  const files = useMemo(() => docs.map((d) => d.path), [docs])
  const names = useMemo(() => new Map(docs.map((d) => [d.path, d.name])), [docs])
  const nameOf = useCallback((path: string) => names.get(path) ?? baseName(path), [names])
  const projectPaths = useMemo(() => new Set(projectDocuments.map((d) => d.path)), [projectDocuments])
  const statusLabel = scope === "project" ? (
    <><FolderOpen className="h-3 w-3 shrink-0" /><span className="truncate">project — {projectSlug}</span></>
  ) : (
    <><Layers className="h-3 w-3 shrink-0" /><span className="truncate">all documents</span></>
  )

  // Hover "+" on global rows to copy a document into the current project
  const renderRowSuffix = useCallback((path: string) => {
    if (scope !== "global" || !onAddToProject || !projectSlug || projectPaths.has(path)) return null
    return (
      <span
        role="button"
        tabIndex={-1}
        onClick={(e) => { e.stopPropagation(); onAddToProject(path) }}
        className="rounded p-0.5 text-ink-faint opacity-0 group-hover:opacity-100 hover:text-ink hover:bg-surface transition"
      >
        <Plus className="h-3 w-3" />
      </span>
    )
  }, [scope, onAddToProject, projectSlug, projectPaths])

  return (
    <FileViewer
      kind="documents"
      files={files}
      onSelect={onAttach}
      onClose={onClose}
      placeholder="Search documents…"
      emptyLabel="No documents"
      statusLabel={statusLabel}
      renderRowSuffix={renderRowSuffix}
      onArrowLeft={projectSlug ? () => setScope((s) => (s === "project" ? "global" : "project")) : undefined}
      nameOf={nameOf}
    />
  )
}
