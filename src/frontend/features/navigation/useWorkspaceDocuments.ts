// The sidebar's loose notes and project documents, with the actions that create, move, upload and delete them.
// - The lists are shared resources every tab reads; each action refreshes them itself
// - A move is announced as soon as the backend answers it: until then an open editor still saves to the old path
// - Uploads pick files through the platform module (`@/lib/platform`), the browser's or the desktop app's chooser
"use client"

import { useMemo, useState } from "react"
import { fileItem, type WorkspaceItem } from "@/contexts/TabContext"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import type { FileTreeCreateChoice } from "@/components/ui/file-tree/FileTree"
import { useResource, useResourceFamily } from "@/hooks/useResource"
import {
  addRootFilesToProject, createArchitectureSource, createDocument, createWorkbenchDocument, moveDocument, moveDocumentToFolder,
  promoteToTexProject, removeDocument, writeBinaryDocument, announceFileMove, announceFileRemoval, notesResource,
  projectDocumentsResource, refreshProjectDocuments, templateSetsResource,
} from "@/lib/client"
import { isArchitecturePath } from "@/lib/domain/architecturePaths"
import type { ProjectDocument, ProjectListItem } from "@/lib/domain/projects"
import { platform } from "@/lib/platform"
import { errorMessage } from "@/lib/utils"

/** The notes while they load. */
const NO_NOTES: ProjectDocument[] = []

/** Whether `path` is a file stored in a project (not a canvas or a file on disk), the kind that can move into a folder. */
export const isStoredProjectFile = (path: string) => /^project\/[^/]+\/document\//.test(path) && !path.endsWith(".canvas")

/** Kinds the files folder's `+` creates. */
const FILE_KINDS = ["Markdown", "LaTeX"]

/** The LaTeX template choice for a plain `.tex` file, listed before the server's template sets. */
const BLANK_TEMPLATE = "Blank"

/** `name` as a LaTeX file name: `.tex` appended unless it has it. */
const latexName = (name: string) => (name.toLowerCase().endsWith(".tex") ? name : `${name}.tex`)

/** `name` as a Markdown file name: `.md` appended unless it names its own extension. */
const markdownName = (name: string) => (/\.[^./]+$/.test(name) ? name : `${name}.md`)

interface WorkspaceDocumentsOptions {
  projects: ProjectListItem[]
  moveHistory: (path: string, scope: string) => Promise<void>
  /** Whether files of the workbench's kinds open in it. */
  workbench?: boolean
  onItemOpen?: (item: WorkspaceItem) => void
}

/** Loose notes and project documents of the sidebar, with the actions that change them. Every tab shares the lists, `watchDocumentLists` keeps them current. */
export function useWorkspaceDocuments({
  projects, moveHistory, workbench = false, onItemOpen,
}: WorkspaceDocumentsOptions) {
  const { schedule } = useUndoDelete()
  const documents = useResourceFamily("Sidebar project documents", projectDocumentsResource, projects.map((project) => project.slug))
  const notes = useResource("Sidebar notes", notesResource) ?? NO_NOTES
  const [fileError, setFileError] = useState("")

  // The LaTeX templates come from the template sets on the server, none when they fail to load. The next tab switch tries again.
  const templateSets = useResource(null, templateSetsResource, workbench)
  const templateNames = useMemo(() => new Map((templateSets ?? []).map((set) => [set.label, set.name])), [templateSets])
  /** The `+` choice of the files folder: the file type, then the template for LaTeX. Absent without the workbench, files are Markdown then. */
  const newFileChoice = useMemo((): FileTreeCreateChoice | undefined => {
    if (!workbench) return undefined
    const templates = { label: "Template", options: [BLANK_TEMPLATE, ...templateNames.keys()], initial: BLANK_TEMPLATE, floating: true }
    return { label: "File type", options: FILE_KINDS, initial: "Markdown", floating: true, then: templateNames.size ? { LaTeX: templates } : undefined }
  }, [workbench, templateNames])

  /** Create `name` in `scope`, read its list again and hand the new path to `open`. Rejects when the name is taken. */
  const createAndOpen = async (scope: string, name: string, open: (path: string) => void) => {
    const { path } = await createDocument(scope, name)
    await refreshProjectDocuments(scope)
    open(path)
  }

  /** Open project file `path`: a workbench file (`.tex .bib .sty .cls`, `.md`) in the workbench where available, notes and the rest in the document editor. */
  const selectDocument = (path: string, scope: string) => onItemOpen?.(fileItem(path, scope || null, workbench))

  /**
   * Create a `kind` file `name` in project `scope` and open it, a LaTeX file from the template set labelled `template`.
   *
   * - LaTeX lives on disk: a plain `.tex` for `BLANK_TEMPLATE` or no template, a folder with `main.tex` for a template set
   * - Markdown and unknown kinds live in the project until the workbench opens them
   */
  const createFile = async (scope: string, name: string, kind: string, template?: string) => {
    if (workbench && kind === "LaTeX") {
      const path = await createWorkbenchDocument(scope, latexName(name), template && templateNames.get(template))
      await refreshProjectDocuments(scope)
      selectDocument(path, scope)
    } else {
      await createAndOpen(scope, markdownName(name), (path) => selectDocument(path, scope))
    }
  }

  /** Move a canvas, stored project file or chat history `path` into `scope`; architecture sources stay. */
  const move = async (path: string, scope: string) => {
    if (isArchitecturePath(path)) return
    if (path.endsWith(".canvas") || isStoredProjectFile(path)) {
      const from = Object.entries(documents).find(([, docs]) => docs.some((doc) => doc.path === path))?.[0] ?? ""
      if (from !== scope) {
        const moved = await moveDocument(path, from, scope)
        announceFileMove({ from: path, to: moved.path })
        await Promise.all([refreshProjectDocuments(from), refreshProjectDocuments(scope)])
      }
    } else {
      await moveHistory(path, scope)
    }
  }

  /** Move the stored project file `path` into the mounted `folder`, where it then behaves as a mounted file. */
  const moveToFolder = async (path: string, folder: string) => {
    const moved = await moveDocumentToFolder(path, folder)
    announceFileMove({ from: path, to: moved.path })
    // The stored key `project/<slug>/document/…` names the project that listed it.
    await refreshProjectDocuments(path.split("/")[1])
  }

  /** Turn project `scope`'s workbench `.tex` at `path` into its LaTeX project folder, which the list then shows as a folder. */
  const promote = async (path: string, scope: string) => {
    setFileError("")
    try {
      await promoteToTexProject(scope, path)
    } catch (cause) {
      setFileError(errorMessage(cause, "Could not make a LaTeX project"))
    }
    await refreshProjectDocuments(scope)
  }

  /** Pick files from this device and store them as new documents of project `scope`, naming the ones refused. */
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

  /** Delete `document` after the undo window, with the `alsoRemove` documents that hang under it (a PDF's extraction). */
  const remove = ({ path, name }: ProjectDocument, scope: string, alsoRemove: ProjectDocument[] = []) => {
    schedule(`document:${scope}:${path}`, name, async () => {
      for (const target of [path, ...alsoRemove.map((extra) => extra.path)]) {
        for (const removed of await removeDocument(scope, target)) announceFileRemoval(removed)
      }
      await refreshProjectDocuments(scope)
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
    onItemOpen?.({ kind: "architecture", path: `graph/${slug}/`, projectSlug: slug })
  }

  return {
    documents, notes, createAndOpen, selectDocument, createFile, newFileChoice, move, moveToFolder, promote, remove, importFiles,
    uploadFiles, fileError, hasArchitecture, openArchitecture,
  }
}
