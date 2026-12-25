// Project mutations (create, rename, archive, delete) bound to the shared project list.
// - Which project a chat belongs to is the tab's `projectSlug`, never provider state
"use client"

import { createContext, useCallback, useContext, useMemo, type ReactNode } from "react"
import { displayName, type ProjectListItem } from "@/lib/domain/projects"
import { useRequiredContext } from "@/hooks/useRequiredContext"
import { useResource } from "@/hooks/useResource"
import {
  forgetProjectDocuments, projectsResource, refresh,
  createProject as apiCreateProject, deleteProject as apiDeleteProject,
  setProjectArchived as apiSetProjectArchived, renameProject as apiRenameProject,
} from "@/lib/client"

interface ProjectContextState {
  projects: ProjectListItem[]
  refreshProjects: () => Promise<void>
  createProject: (name: string) => Promise<string>
  deleteProject: (name: string) => Promise<void>
  setProjectArchived: (slug: string, archived: boolean) => Promise<void>
  renameProject: (slug: string, name: string) => Promise<string>
}

const ProjectContext = createContext<ProjectContextState | null>(null)

export function useProject(): ProjectContextState {
  return useRequiredContext(ProjectContext, "useProject must be used within ProjectProvider")
}

const NO_PROJECTS: ProjectListItem[] = []

/** `(slug, path)` to the display name project `slug` gives its file `path`; none outside a ProjectProvider. */
export function useDisplayName(): (slug: string | null | undefined, path: string) => string | undefined {
  const projects = useContext(ProjectContext)?.projects ?? NO_PROJECTS
  return useCallback((slug, path) => displayName(projects, slug, path), [projects])
}

/** Binds the project mutations to the shared project list. Which project a chat belongs to is the tab's `projectSlug`, never provider state. */
export function ProjectProvider({ children }: { children: ReactNode }) {
  const projects = useResource("Projects", projectsResource) ?? NO_PROJECTS
  const refreshProjects = useCallback(() => refresh(projectsResource), [])

  const thenRefresh = useCallback(async <T,>(call: Promise<T>) => {
    const result = await call
    await refreshProjects()
    return result
  }, [refreshProjects])

  const createProject = useCallback(async (name: string) => (await thenRefresh(apiCreateProject(name))).slug, [thenRefresh])
  const deleteProject = useCallback(async (slug: string) => {
    await apiDeleteProject(slug)
    forgetProjectDocuments(slug)
    await refreshProjects()
  }, [refreshProjects])
  const setProjectArchived = useCallback((slug: string, archived: boolean) => thenRefresh(apiSetProjectArchived(slug, archived)), [thenRefresh])
  const renameProject = useCallback(async (slug: string, name: string) => {
    const renamed = (await apiRenameProject(slug, name)).slug
    if (renamed !== slug) forgetProjectDocuments(slug)
    await refreshProjects()
    return renamed
  }, [refreshProjects])

  const value = useMemo<ProjectContextState>(
    () => ({ projects, refreshProjects, createProject, deleteProject, setProjectArchived, renameProject }),
    [projects, refreshProjects, createProject, deleteProject, setProjectArchived, renameProject],
  )

  return (
    <ProjectContext.Provider value={value}>
      {children}
    </ProjectContext.Provider>
  )
}
