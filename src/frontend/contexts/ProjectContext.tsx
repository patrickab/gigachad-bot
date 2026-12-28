// Shares the project list and the actions that create, rename, archive and delete projects.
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

const refreshProjects = () => refresh(projectsResource)

async function thenRefresh<T>(call: Promise<T>): Promise<T> {
  const result = await call
  await refreshProjects()
  return result
}

const createProject = async (name: string) => (await thenRefresh(apiCreateProject(name))).slug

async function deleteProject(slug: string) {
  await apiDeleteProject(slug)
  forgetProjectDocuments(slug)
  await refreshProjects()
}

const setProjectArchived = (slug: string, archived: boolean) => thenRefresh(apiSetProjectArchived(slug, archived))

async function renameProject(slug: string, name: string) {
  const renamed = (await apiRenameProject(slug, name)).slug
  if (renamed !== slug) forgetProjectDocuments(slug)
  await refreshProjects()
  return renamed
}

/** Looks up the name a project gives one of its files; finds none outside a `ProjectProvider`. */
export function useDisplayName(): (slug: string | null | undefined, path: string) => string | undefined {
  const projects = useContext(ProjectContext)?.projects ?? NO_PROJECTS
  return useCallback((slug, path) => displayName(projects, slug, path), [projects])
}

export function ProjectProvider({ children }: { children: ReactNode }) {
  const projects = useResource("Projects", projectsResource) ?? NO_PROJECTS
  const value = useMemo<ProjectContextState>(
    () => ({ projects, createProject, deleteProject, setProjectArchived, renameProject }),
    [projects],
  )

  return (
    <ProjectContext.Provider value={value}>
      {children}
    </ProjectContext.Provider>
  )
}
