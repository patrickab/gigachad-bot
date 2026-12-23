// The phone's workbench channel list (`/m/workbench`): each project's workbench documents (Markdown and LaTeX), grouped
// by project, each opening `/m/document`.
// - A document belongs here when the desktop opens it in the workbench (`opensInWorkbench`): loose notes stay out, since
//   they open in the document editor and the backend refuses to prepare them
// - A promoted LaTeX project is one folder entry: its workbench files inside (`children`) are listed by their disk paths
// - Reads the shared document lists of `@/lib/client` and keeps them current through `watchDocumentLists` while shown;
//   archived projects are left out, a project without workbench documents shows no group
"use client"

import Link from "next/link"
import { useEffect } from "react"
import { ChevronRight, FileText, Sigma } from "lucide-react"
import { projectDocumentsResource, projectsResource, watchDocumentLists } from "@/lib/client"
import type { FileTreeNode } from "@/lib/domain/files"
import type { ProjectDocument, ProjectListItem } from "@/lib/domain/projects"
import { opensInWorkbench, workbenchKindOf } from "@/lib/domain/workbench"
import { useResourceOnMount } from "@/hooks/useResource"
import { ErrorText } from "@/components/ui/ErrorText"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { documentHref } from "../routes"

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

/** Every active project's workbench documents, grouped by project. */
export function WorkbenchList() {
  const projects = useResourceOnMount(projectsResource)
  const activeProjects = projects.value?.filter((project) => !project.archived) ?? []
  useEffect(() => watchDocumentLists(), [])
  if (projects.error) return <ErrorText className="px-4 py-3">{projects.error}</ErrorText>
  if (!projects.value) return <LoadingPlaceholder />
  return (
    <div className="flex flex-col gap-4 py-3">
      {activeProjects.map((project) => <ProjectDocuments key={project.slug} project={project} />)}
    </div>
  )
}

function ProjectDocuments({ project }: { project: ProjectListItem }) {
  const documents = useResourceOnMount(projectDocumentsResource(project.slug))
  if (documents.error) return <ErrorText className="px-4">{documents.error}</ErrorText>
  if (!documents.value) return null
  const entries = workbenchEntriesOf(documents.value)
  if (entries.length === 0) return null
  return (
    <section aria-label={project.name}>
      <h2 className="px-4 pb-1 text-xs font-medium uppercase tracking-wide text-ink-faint">{project.name}</h2>
      <ul>
        {entries.map((entry) => (
          <li key={entry.path}>
            <Link href={documentHref(entry.path)} className="flex min-h-11 items-center gap-3 px-4 py-2 text-sm active:bg-hover">
              <DocumentIcon path={entry.path} />
              <span className="min-w-0 flex-1 truncate">{entry.name}</span>
              <ChevronRight className="h-4 w-4 shrink-0 text-ink-faint" aria-hidden="true" />
            </Link>
          </li>
        ))}
      </ul>
    </section>
  )
}

function DocumentIcon({ path }: { path: string }) {
  const Icon = workbenchKindOf(path) === "latex" ? Sigma : FileText
  return <Icon className="h-4 w-4 shrink-0 text-ink-subtle" aria-hidden="true" />
}
