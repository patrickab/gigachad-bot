// The phone's workbench channel list (`/m/workbench`): each project's workbench documents (Markdown and LaTeX), grouped
// by project, each opening `/m/document`.
// - A document belongs here when the desktop opens it in the workbench (`opensInWorkbench`): loose notes stay out, since
//   they open in the document editor and the backend refuses to prepare them
// - A promoted LaTeX project is one folder entry: its workbench files inside (`children`) are listed by their disk paths
// - A project with a folder also lists the LaTeX projects in it, which no document list holds
// - Reads the shared document lists of `@/lib/client` and keeps them current through `watchDocumentLists` while shown;
//   archived projects are left out, a project without workbench documents shows no group
"use client"

import { useEffect } from "react"
import { FileText, Sigma } from "lucide-react"
import { listRootFiles, projectDocumentsResource, projectsResource, watchDocumentLists } from "@/lib/client"
import type { FileTreeNode } from "@/lib/domain/files"
import type { ProjectDocument, ProjectListItem } from "@/lib/domain/projects"
import { opensInWorkbench, workbenchKindOf } from "@/lib/domain/workbench"
import { baseName, dirName, isInside, PATH_COLLATOR, relativeIn } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"
import { useLoaded } from "@/hooks/useLoaded"
import { useResourceOnMount } from "@/hooks/useResource"
import { startInteraction } from "@/lib/perf"
import { ErrorText } from "@/components/ui/ErrorText"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { documentHref } from "../routes"
import { EmptyNote, LinkRow, SectionHeading, useShownSurface } from "../ui"

/** A listed workbench document: the path `/m/document` opens and the name shown. */
export interface WorkbenchEntry {
  path: string
  name: string
}

/** The workbench files of a folder entry's tree, depth first. */
function workbenchFilesIn(nodes: readonly FileTreeNode[]): WorkbenchEntry[] {
  return nodes.flatMap((node) => {
    if (node.children) return workbenchFilesIn(node.children)
    return opensInWorkbench(node.path) ? [{ path: node.path, name: node.name }] : []
  })
}

/** The workbench documents of a project's document list: its own workbench files, then those inside its folder entries. */
export function workbenchEntriesOf(documents: readonly ProjectDocument[]): WorkbenchEntry[] {
  return documents.flatMap((document) => {
    if (document.children) return workbenchFilesIn(document.children)
    return opensInWorkbench(document.path) ? [{ path: document.path, name: document.name }] : []
  })
}

/** The LaTeX files to open a folder's projects by: each `main.tex`, and the `.tex` files no folder above has one for. */
export function texEntriesOf(paths: readonly string[], folder: string): WorkbenchEntry[] {
  const sources = paths.filter((path) => isInside(path, folder) && path.endsWith(".tex"))
  const mains = sources.filter((path) => baseName(path) === "main.tex")
  const mainFolders = mains.map(dirName)
  const others = sources.filter((path) => !mainFolders.some((main) => isInside(path, main)))
  return [...mains, ...others].sort(PATH_COLLATOR.compare).map((path) => ({ path, name: relativeIn(folder, path) }))
}

const listAllRootFiles = async () => (await listRootFiles()).files.map((file) => file.path)

/** Every active project's workbench documents and the LaTeX in its folder, grouped by project. */
export function WorkbenchList() {
  const projects = useResourceOnMount(projectsResource)
  const files = useLoaded("all", listAllRootFiles)
  useEffect(() => watchDocumentLists(), [])
  useShownSurface("workbench", { isReady: !!projects.value && !!files.value })
  if (projects.error) return <ErrorText className="px-4 py-3">{projects.error}</ErrorText>
  if (!projects.value || (!files.value && !files.error)) return <LoadingPlaceholder />
  const active = projects.value.filter((project) => !project.archived)
  // A project whose folder lies inside another's keeps its files to itself
  const folders = active.flatMap((project) => project.folder ?? [])
  const ownFiles = (project: ProjectListItem): WorkbenchEntry[] => {
    const root = project.folder
    if (!root) return []
    const inner = folders.filter((other) => other !== root && isInside(other, root))
    return texEntriesOf((files.value ?? []).filter((path) => !inner.some((folder) => isInside(path, folder))), root)
  }
  return (
    <div className="flex flex-col py-1">
      <ErrorText className="px-4 py-2">{files.error ? errorMessage(files.error, "Could not list the files") : null}</ErrorText>
      {active.map((project) => <ProjectDocuments key={project.slug} project={project} texEntries={ownFiles(project)} />)}
      <div className="hidden only:block"><EmptyNote>No documents yet</EmptyNote></div>
    </div>
  )
}

function ProjectDocuments({ project, texEntries }: { project: ProjectListItem; texEntries: readonly WorkbenchEntry[] }) {
  const documents = useResourceOnMount(projectDocumentsResource(project.slug))
  if (documents.error) return <ErrorText className="px-4">{documents.error}</ErrorText>
  const stored = workbenchEntriesOf(documents.value ?? [])
  const entries = [...stored, ...texEntries.filter((entry) => !stored.some((other) => other.path === entry.path))]
  if (entries.length === 0) return null
  return (
    <section aria-label={project.name}>
      <SectionHeading>{project.name}</SectionHeading>
      {entries.map((entry) => <LinkRow key={entry.path} href={documentHref(entry.path)} onClick={() => startInteraction("open_file", { key: entry.path })} icon={workbenchKindOf(entry.path) === "latex" ? Sigma : FileText} label={entry.name} />)}
    </section>
  )
}
