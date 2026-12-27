// The phone's canvas channel list (`/m/canvases`): the global canvases, then each project's, grouped by project.
// - A document is a canvas when its path ends in `.canvas`; every other document stays out of the list
// - Reads the shared document lists of `@/lib/client` and keeps them current through `watchDocumentLists` while shown
// - Archived projects are left out, as in the desktop sidebar; a project without canvases shows no group
"use client"

import { useEffect } from "react"
import { Shapes } from "lucide-react"
import { notesResource, projectDocumentsResource, projectsResource, watchDocumentLists } from "@/lib/client"
import type { ProjectDocument, ProjectListItem } from "@/lib/domain/projects"
import { useResourceOnMount } from "@/hooks/useResource"
import { startInteraction } from "@/lib/perf"
import { ErrorText } from "@/components/ui/ErrorText"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { canvasHref } from "../routes"
import { EmptyNote, LinkRow, SectionHeading, useShownSurface } from "../ui"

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
  useShownSurface("workbench", { isReady: !!projects.value })
  return (
    <div className="flex flex-col py-1">
      <GlobalCanvases />
      {projects.error && <ErrorText className="px-4">{projects.error}</ErrorText>}
      {activeProjects.map((project) => <ProjectCanvases key={project.slug} project={project} />)}
      <div className="hidden only:block"><EmptyNote>No canvases yet</EmptyNote></div>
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
      <SectionHeading>{title}</SectionHeading>
      {canvases.map((canvas) => <LinkRow key={canvas.path} href={canvasHref(canvas.path)} onClick={() => startInteraction("open_file", { key: canvas.path })} icon={Shapes} label={canvasName(canvas.name)} />)}
    </section>
  )
}
