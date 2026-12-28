// A chat's document picker: project and global documents to attach, opened and closed with Alt+X.
"use client"

import { useCallback, useMemo, useState, type RefObject } from "react"
import type { ChatInputHandle } from "@/features/conversation/composer/ChatInput"
import {
  addDocument, loadFileViewerText, uploadFile, allDocumentsResource, projectDocumentsResource,
} from "@/lib/client"
import { attachFailure, attachToComposer } from "@/features/chat/attachToComposer"
import { architectureSource, isArchitecturePath } from "@/lib/domain/architecturePaths"
import { renderCanvasTextToJpeg } from "@/lib/canvasRender"
import type { ProjectDocument } from "@/lib/domain/projects"
import { baseName } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"
import { useEventListener } from "@/hooks/useEventListener"
import { useQuietResource, useQuietResourceFamily } from "@/hooks/useResource"

const NO_DOCUMENTS: ProjectDocument[] = []

export function useProjectDocuments({
  isActive,
  chatShown,
  projectSlug,
  chatId,
  chatInputRef,
  track,
}: {
  isActive: boolean
  chatShown: boolean
  projectSlug: string | null
  chatId: string
  chatInputRef: RefObject<ChatInputHandle | null>
  track: <T>(work: () => Promise<T>) => Promise<T>
}) {
  const [documentOpen, setDocumentOpen] = useState(false)
  // The sidebar's shared lists, which change events keep current. A failed read leaves the picker empty without the startup banner.
  const projectDocuments = useQuietResourceFamily(projectDocumentsResource, projectSlug ? [projectSlug] : [])[projectSlug ?? ""] ?? NO_DOCUMENTS
  const allDocuments = useQuietResource(allDocumentsResource, documentOpen) ?? NO_DOCUMENTS
  const [attachError, setAttachError] = useState("")

  const architectureSources = useMemo(() => projectDocuments.filter((document) => isArchitecturePath(document.path)), [projectDocuments])

  const handleDocumentSelect = useCallback(async (path: string) => {
    setDocumentOpen(false)
    // A canvas is attached as a picture of its saved content, which leaves its windows out
    if (path.endsWith(".canvas")) {
      setAttachError("")
      try {
        const picture = await renderCanvasTextToJpeg(await loadFileViewerText(path))
        if (!picture) throw new Error("it holds no ink, text or images")
        const name = baseName(path).replace(/\.canvas$/, ".jpg")
        const file = new File([picture.jpeg], name, { type: "image/jpeg" })
        const att = await uploadFile(chatId, file, projectSlug, true)
        chatInputRef.current?.addAttachment(att)
        if (picture.isMissingWindows) setAttachError(`The picture of ${baseName(path)} is attached, its windows are left out`)
      } catch (cause) {
        setAttachError(attachFailure(path, cause))
      }
    } else {
      await attachToComposer(chatInputRef, track, path, setAttachError)
    }
  }, [chatInputRef, track, chatId, projectSlug])

  const openDocuments = useCallback(() => setDocumentOpen(true), [])

  const handleAttachArchitecture = useCallback(async () => {
    if (!projectSlug) return
    setAttachError("")
    try {
      await track(async () => {
        const texts = await Promise.all(architectureSources.map(async (source) => ({ path: architectureSource(source.path), text: await loadFileViewerText(source.path) })))
        const content = `# ${projectSlug} architecture\n\n${texts.map(({ path, text }) => `## ${path}\n\n\`\`\`likec4\n${text}\n\`\`\``).join("\n\n")}`
        const file = new File([content], `${projectSlug}-architecture-${crypto.randomUUID().slice(0, 8)}.txt`, { type: "text/plain" })
        const attachment = await uploadFile(chatId, file, projectSlug)
        chatInputRef.current?.addAttachment({ ...attachment, content })
      })
    } catch (cause) {
      setAttachError(errorMessage(cause, "Could not attach architecture"))
    }
  }, [projectSlug, architectureSources, chatId, chatInputRef, track])

  const handleAddDocToProject = useCallback(async (path: string) => {
    if (!projectSlug) return
    setAttachError("")
    try {
      await addDocument(projectSlug, path)
    } catch (cause) {
      setAttachError(`Could not add ${baseName(path)} to the project: ${errorMessage(cause, "unknown error")}`)
    }
  }, [projectSlug])

  useEventListener("window", "keydown", (e) => {
    if (e.altKey && (e.key === "x" || e.key === "X")) {
      e.preventDefault()
      setDocumentOpen((open) => !open)
    }
  }, { active: isActive && chatShown })

  return {
    documentOpen,
    setDocumentOpen,
    projectDocuments,
    allDocuments,
    /** Why the last file was not attached or added to the project, or what a canvas picture leaves out. */
    attachError,
    setAttachError,
    handleAttachArchitecture: architectureSources.length > 0 ? handleAttachArchitecture : undefined,
    openDocuments,
    handleDocumentSelect,
    handleAddDocToProject,
  }
}
