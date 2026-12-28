// A text attachment edited in Neovim, stored through the preview's `onContentChange`.
"use client"

import { useCallback } from "react"
import type { Attachment } from "@/lib/domain/types"
import { NeovimEditor, useNeovimTerminal } from "@/features/editor/NeovimEditor"
import type { ContentChange } from "./AttachmentView"

/** `:w` stores the buffer, read-only without `onContentChange`; `:q` closes. */
export function NeovimAttachment({ attachment, content, onContentChange, onClose }: {
  attachment: Attachment
  content: string
  onContentChange?: ContentChange
  onClose: () => void
}) {
  // The buffer takes the stored text, which may hold merged changes of the source: else the next `:w` drops them
  const save = useCallback(async (text: string, _path: string, base: string) => {
    if (!onContentChange) return content
    return await onContentChange(text, base) ?? text
  }, [content, onContentChange])
  const session = useNeovimTerminal({ key: attachment.name, path: attachment.name, filename: attachment.name, content }, save, onClose)
  return <NeovimEditor terminal={session.terminal} status={session.status} onRestart={session.restart} />
}
