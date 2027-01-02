// Renames, archives and deletes projects of the sidebar.
"use client"

import { useProject } from "@/contexts/ProjectContext"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import type { ProjectListItem } from "@/lib/domain/projects"
import { useBranchActions } from "./BranchContext"

export interface ProjectRenameHandlers {
  /** Saves the open documents of project `slug`, null without one. False keeps the project from being renamed. */
  saveProjectDocuments: (slug: string) => Promise<boolean> | null
  onProjectRenamed: (oldSlug: string, newSlug: string) => void
}

export function useProjectActions({ saveProjectDocuments, onProjectRenamed }: ProjectRenameHandlers) {
  const { deleteProject, setProjectArchived, renameProject } = useProject()
  const { refreshAll } = useBranchActions()
  const { schedule } = useUndoDelete()
  const { run: archive, pending: archivePending, error: archiveError } = useAsyncAction(setProjectArchived, "Could not update project archive")
  /** Saves the project's open documents, then renames it. Rejects with the reason, e.g. a taken name. */
  const renameProjectTo = async (target: ProjectListItem, name: string) => {
    // The rename moves the files, and their editors reopen from what is stored
    const saving = saveProjectDocuments(target.slug)
    if (saving && !await saving) throw new Error("Not renamed: an open document of the project could not be saved")
    const slug = await renameProject(target.slug, name)
    if (slug !== target.slug) {
      onProjectRenamed(target.slug, slug)
      void refreshAll().catch(() => {})
    }
  }

  /** Archive or restore `slug` unless another archive change is running. */
  const changeArchive = (slug: string, archived: boolean) => {
    if (!archivePending) void archive(slug, archived)
  }

  const removeProject = (project: ProjectListItem) => schedule(`project:${project.slug}`, project.name, () => deleteProject(project.slug))

  return { archiveError, changeArchive, renameProjectTo, removeProject }
}
