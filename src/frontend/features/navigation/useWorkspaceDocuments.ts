// The sidebar's loose notes and project documents, with the actions that create, move, upload and delete them.
"use client"

import { useMemo, useState } from "react"
import { fileItem, type WorkspaceItem } from "@/contexts/TabContext"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import type { FileTreeCreateChoice } from "@/components/ui/file-tree/FileTree"
import { useQuietResourceState, useResource, useResourceFamily } from "@/hooks/useResource"
import {
  addRootFilesToProject, createArchitectureSource, createDocument, createWorkbenchDocument, deleteDocument, moveDocument,
  moveDocumentToFolder, promoteToTexProject, writeBinaryDocument, notesResource, projectDocumentsResource,
  refreshProjectDocuments, templateSetsResource,
} from "@/lib/client"
import type { WorkbenchKind } from "@/lib/domain/workbench"
import { isArchitecturePath } from "@/lib/domain/architecturePaths"
import type { ProjectDocument, ProjectListItem } from "@/lib/domain/projects"
import { platform } from "@/lib/platform"
import { errorMessage } from "@/lib/utils"

const NO_NOTES: ProjectDocument[] = []

/** Whether `path` is a file stored in a project, neither a canvas nor a file on disk. */
export const isStoredProjectFile = (path: string) => /^project\/[^/]+\/document\//.test(path) && !path.endsWith(".canvas")

const FILE_KINDS = ["Markdown", "LaTeX"]

/** The template choice for a plain `.tex` file. */
const BLANK_TEMPLATE = "Blank"

const latexName = (name: string) => (name.toLowerCase().endsWith(".tex") ? name : `${name}.tex`)

/** `name` as a Markdown file name: `.md` appended unless it names its own extension. */
const markdownName = (name: string) => (/\.[^./]+$/.test(name) ? name : `${name}.md`)

interface WorkspaceDocumentsOptions {
  projects: ProjectListItem[]
  moveHistory: (path: string, scope: string) => Promise<void>
  /** The kinds of files that open in a workbench. */
  workbenches: readonly WorkbenchKind[]
  onItemOpen: (item: WorkspaceItem) => void
}

export function useWorkspaceDocuments({
  projects, moveHistory, workbenches, onItemOpen,
}: WorkspaceDocumentsOptions) {
  const hasLatex = workbenches.includes("latex")
  const { schedule } = useUndoDelete()
  const documents = useResourceFamily("Sidebar project documents", projectDocumentsResource, projects.map((project) => project.slug))
  const notes = useResource("Sidebar notes", notesResource) ?? NO_NOTES
  const [fileError, setFileError] = useState("")

  const { value: templateSets, error: templatesError } = useQuietResourceState(templateSetsResource, hasLatex)
  const templateNames = useMemo(() => new Map((templateSets ?? []).map((set) => [set.label, set.name])), [templateSets])
  /** File type and LaTeX template of a new file. Undefined without the LaTeX workbench, where every new file is Markdown. */
  const newFileChoice = useMemo((): FileTreeCreateChoice | undefined => {
    if (!hasLatex) return undefined
    const templates = {
      label: "Template", options: [BLANK_TEMPLATE, ...templateNames.keys()], initial: BLANK_TEMPLATE, floating: true,
      error: templatesError === null ? undefined : `Could not load the templates: ${templatesError}`,
    }
    const hasTemplateStep = templateNames.size > 0 || templatesError !== null
    return { label: "File type", options: FILE_KINDS, initial: "Markdown", floating: true, then: hasTemplateStep ? { LaTeX: templates } : undefined }
  }, [hasLatex, templateNames, templatesError])

  /** Rejects when the name is taken. */
  const createAndOpen = async (scope: string, name: string, open: (path: string) => void) => {
    const { path } = await createDocument(scope, name)
    await refreshProjectDocuments(scope)
    open(path)
  }

  const selectDocument = (path: string, scope: string) => onItemOpen(fileItem(path, scope || null, workbenches))

  /**
   * Create a file in project `scope` and open it.
   *
   * - LaTeX: a folder with `main.tex` from the template set labelled `template`, a plain `.tex` for `BLANK_TEMPLATE` or none
   * - Every other `kind`, and all without the LaTeX workbench: Markdown
   */
  const createFile = async (scope: string, name: string, kind: string, template?: string) => {
    if (hasLatex && kind === "LaTeX") {
      const path = await createWorkbenchDocument(scope, latexName(name), template && templateNames.get(template))
      await refreshProjectDocuments(scope)
      selectDocument(path, scope)
    } else {
      await createAndOpen(scope, markdownName(name), (path) => selectDocument(path, scope))
    }
  }

  /** Move the canvas, stored project file or chat `path` into project `scope`, "" for none. An architecture source stays. */
  const move = async (path: string, scope: string) => {
    if (isArchitecturePath(path)) return
    if (path.endsWith(".canvas") || isStoredProjectFile(path)) {
      const from = Object.entries(documents).find(([, docs]) => docs.some((doc) => doc.path === path))?.[0] ?? ""
      if (from !== scope) await moveDocument(path, from, scope)
    } else {
      await moveHistory(path, scope)
    }
  }

  /** Turn the `.tex` at `path` into a LaTeX project folder. */
  const promote = async (path: string, scope: string) => {
    setFileError("")
    try {
      await promoteToTexProject(scope, path)
    } catch (cause) {
      setFileError(errorMessage(cause, "Could not make a LaTeX project"))
    }
    await refreshProjectDocuments(scope)
  }

  /** Let the user pick files and store them in project `scope`. `fileError` names the refused ones. */
  const uploadFiles = async (scope: string) => {
    const files = await platform.pickFiles({ multiple: true })
    if (files.length === 0) return
    setFileError("")
    const uploads = await Promise.allSettled(files.map((file) => writeBinaryDocument(scope, file.name, file)))
    const refusals = uploads.flatMap((upload, index) => upload.status === "rejected"
      ? [`${files[index].name}: ${errorMessage(upload.reason, "Could not upload")}`]
      : [])
    setFileError(refusals.join("; "))
    await refreshProjectDocuments(scope)
  }

  /** Delete the document and the `alsoRemove` ones after the undo window. */
  const remove = ({ path, name }: ProjectDocument, scope: string, alsoRemove: ProjectDocument[] = []) => {
    schedule(`document:${scope}:${path}`, name, async () => {
      for (const target of [path, ...alsoRemove.map((extra) => extra.path)]) await deleteDocument(scope, target)
    })
  }

  const importFiles = async (scope: string, paths: string[]) => {
    await addRootFilesToProject(scope, paths)
    await refreshProjectDocuments(scope)
  }

  const hasArchitecture = (slug: string) => (documents[slug] ?? []).some((doc) => isArchitecturePath(doc.path))

  const openArchitecture = async (slug: string) => {
    if (!hasArchitecture(slug)) {
      await createArchitectureSource(slug, "system.c4")
      await refreshProjectDocuments(slug)
    }
    onItemOpen({ kind: "architecture", path: `graph/${slug}/`, projectSlug: slug })
  }

  return {
    documents, notes, createAndOpen, selectDocument, createFile, newFileChoice, move, moveToFolder: moveDocumentToFolder, promote, remove, importFiles,
    uploadFiles, fileError, hasArchitecture, openArchitecture,
  }
}
