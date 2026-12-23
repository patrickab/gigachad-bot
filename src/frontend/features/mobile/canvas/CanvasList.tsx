// The phone's canvas channel list (`/m/canvases`): the global canvases, then each project's, grouped by project.
// - A document is a canvas when its path ends in `.canvas`; every other document stays out of the list
// - Reads the shared document lists of `@/lib/client` and keeps them current through `watchDocumentLists` while shown
// - Archived projects are left out, as in the desktop sidebar; a project without canvases shows no group
"use client"

import Link from "next/link"
import { useEffect } from "react"
import { ChevronRight, Shapes } from "lucide-react"
import { notesResource, projectDocumentsResource, projectsResource, watchDocumentLists } from "@/lib/client"
import type { ProjectDocument, ProjectListItem } from "@/lib/domain/projects"
import { useResourceOnMount } from "@/hooks/useResource"
import { ErrorText } from "@/components/ui/ErrorText"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { canvasHref } from "../routes"

const CANVAS_EXTENSION = ".canvas"

export function isCanvasPath(path: string): boolean {
  return path.endsWith(CANVAS_EXTENSION)
}

/** A canvas's name as listed: its display name without the `.canvas` extension. */
export function canvasName(nameOrPath: string): string {
  const fileName = nameOrPath.split("/").pop() ?? nameOrPath
  return fileName.endsWith(CANVAS_EXTENSION) ? fileName.slice(0, -CANVAS_EXTENSION.length) : fileName
}

/** Every global and project canvas, grouped by project. */
export function CanvasList() {
  const projects = useResourceOnMount(projectsResource)
  const activeProjects = projects.value?.filter((project) => !project.archived) ?? []
  useEffect(() => watchDocumentLists(), [])
  return (
    <div className="flex flex-col gap-4 py-3">
      <GlobalCanvases />
      {projects.error && <ErrorText className="px-4">{projects.error}</ErrorText>}
      {activeProjects.map((project) => <ProjectCanvases key={project.slug} project={project} />)}
    </div>
  )
}

function GlobalCanvases() {
  const notes = useResourceOnMount(notesResource)
  if (notes.error) return <ErrorText className="px-4">{notes.error}</ErrorText>
  if (!notes.value) return <LoadingPlaceholder />
  return <CanvasGroup title="Global" documents={notes.value} />
}

function ProjectCanvases({ project }: { project: ProjectListItem }) {
  const documents = useResourceOnMount(projectDocumentsResource(project.slug))
  if (documents.error) return <ErrorText className="px-4">{documents.error}</ErrorText>
  if (!documents.value) return null
  return <CanvasGroup title={project.name} documents={documents.value} />
}

function CanvasGroup({ title, documents }: { title: string; documents: ProjectDocument[] }) {
  const canvases = documents.filter((document) => isCanvasPath(document.path))
  if (canvases.length === 0) return null
  return (
    <section aria-label={title}>
      <h2 className="px-4 pb-1 text-xs font-medium uppercase tracking-wide text-ink-faint">{title}</h2>
      <ul>
        {canvases.map((canvas) => (
          <li key={canvas.path}>
            <Link href={canvasHref(canvas.path)} className="flex min-h-11 items-center gap-3 px-4 py-2 text-sm active:bg-hover">
              <Shapes className="h-4 w-4 shrink-0 text-ink-subtle" aria-hidden="true" />
              <span className="min-w-0 flex-1 truncate">{canvasName(canvas.name)}</span>
              <ChevronRight className="h-4 w-4 shrink-0 text-ink-faint" aria-hidden="true" />
            </Link>
          </li>
        ))}
      </ul>
    </section>
  )
}
