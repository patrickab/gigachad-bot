// A text attachment edited in Neovim, stored through the preview's `onContentChange`.
// - A save answers the stored text, which may hold changes merged from its source: the buffer has to take it, or the next `:w` drops them
"use client"

import { useCallback } from "react"
import type { Attachment } from "@/lib/domain/types"
import { NeovimEditor, useNeovimTerminal } from "@/features/editor/NeovimEditor"
import type { ContentChange } from "./AttachmentView"

/** Text attachment in Neovim: `:w` stores the buffer through `onContentChange` (read-only without it), `:q` closes. */
export function NeovimAttachment({ attachment, content, onContentChange, onClose }: {
  attachment: Attachment
  content: string
  onContentChange?: ContentChange
  onClose: () => void
}) {
  const save = useCallback(async (text: string, _path: string, base: string) => {
    if (!onContentChange) return content
    return await onContentChange(text, base) ?? text
  }, [content, onContentChange])
  const session = useNeovimTerminal({ key: attachment.name, path: attachment.name, filename: attachment.name, content }, save, onClose)
  return <NeovimEditor terminal={session.terminal} status={session.status} onRestart={session.restart} />
}
