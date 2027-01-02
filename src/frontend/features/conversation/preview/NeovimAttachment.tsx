// A text attachment edited in Neovim, stored through the preview's `onContentChange`.
"use client"

import { useState } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import type { Attachment } from "@/lib/domain/types"
import { NeovimEditor, useNeovimTerminal } from "@/features/editor/NeovimEditor"
import { useSavesOnMove } from "@/features/editor/openDocuments"
import { errorMessage } from "@/lib/utils"
import type { ContentChange } from "./AttachmentView"

/** `:w` and `saveOpenDocument(editorId)` store the buffer, read-only without `onContentChange`; `:q` closes. */
export function NeovimAttachment({ editorId, attachment, content, onContentChange, onClose }: {
  editorId: string
  attachment: Attachment
  content: string
  onContentChange?: ContentChange
  onClose: () => void
}) {
  const [error, setError] = useState<string | null>(null)
  // The buffer takes the stored text, which may hold merged changes of the source: else the next `:w` drops them
  const save = async (text: string, _path: string, base: string) => {
    if (!onContentChange) return content
    const stored = await onContentChange(text, base) ?? text
    setError(null)
    return stored
  }
  const session = useNeovimTerminal({ key: attachment.name, path: attachment.name, filename: attachment.name, content }, save, onClose)
  useSavesOnMove(editorId, async () => {
    if (!onContentChange) return true
    try {
      await session.saveUnsaved(attachment.name)
      setError(null)
      return true
    } catch (cause) {
      setError(errorMessage(cause, "The text could not be saved, so the preview stays open"))
      return false
    }
  })
  return <>
    <ErrorText className="px-4 pb-1">{error}</ErrorText>
    <NeovimEditor terminal={session.terminal} status={session.status} onRestart={session.restart} />
  </>
}
