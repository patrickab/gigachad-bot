// The composer's draft attachments: uploads in flight, intake of files and references, removal and preview.
"use client"

import { useCallback, useState } from "react"
import { uploadFile, attachReference } from "@/lib/client"
import { readReferences, saveAttachmentEdit, withReferenceRead } from "@/features/chat/attachments"
import type { Attachment } from "@/lib/domain/types"

/** The composer's draft attachments: uploads in flight, intake, removal, and the full preview of one of them. */
export function useDraftAttachments(chatId: string, slug: string | null) {
  const [attachments, setAttachments] = useState<Attachment[]>([])
  const [uploadingNames, setUploadingNames] = useState<ReadonlySet<string>>(new Set())
  // Name of the draft attachment whose full preview is open. Earlier messages' chips open the chat's preview.
  const [previewName, setPreviewName] = useState<string | null>(null)
  // Uploaded PDFs whose MinerU extraction the user has not yet accepted or declined.
  const [unchosen, setUnchosen] = useState<ReadonlySet<string>>(new Set())

  const replaceNamed = (name: string, update: (attachment: Attachment) => Attachment) =>
    setAttachments((prev) => prev.map((a) => a.name === name ? update(a) : a))

  /** Add `attachment`, replacing a draft attachment of the same name. */
  const add = useCallback((attachment: Attachment) => setAttachments((prev) => {
    const existing = prev.findIndex((a) => a.name === attachment.name)
    if (existing < 0) return [...prev, attachment]
    const copy = [...prev]
    copy[existing] = attachment
    return copy
  }), [])
  const remove = useCallback((name: string) => setAttachments((prev) => prev.filter((a) => a.name !== name)), [])
  const clear = useCallback(() => setAttachments([]), [])

  /** Upload `file` and append it; `name` marks its chip as uploading meanwhile. A failed upload attaches nothing. */
  const upload = useCallback((file: File, name: string) => {
    setUploadingNames((prev) => new Set(prev).add(name))
    uploadFile(chatId, file, slug)
      .then((att) => {
        setAttachments((prev) => [...prev, att])
        if (att.mime === "application/pdf") setUnchosen((prev) => new Set(prev).add(att.name))
      })
      .catch(() => {})
      .finally(() => setUploadingNames((prev) => { const next = new Set(prev); next.delete(name); return next }))
  }, [chatId, slug])

  /** Settle the PDF `name`'s choice: a MinerU extraction at send (`extract`), or no text at all. */
  const chooseExtraction = useCallback((name: string, extract: boolean) => {
    setUnchosen((prev) => { const next = new Set(prev); next.delete(name); return next })
    if (!extract) setAttachments((prev) => prev.map((a) => a.name === name ? { ...a, noExtract: true } : a))
  }, [])

  const edit = async (name: string, content: string) => {
    const attachment = attachments.find((a) => a.name === name)
    if (!attachment) return
    const saved = await saveAttachmentEdit(attachment, content)
    replaceNamed(name, () => saved)
  }

  /** Open a draft attachment's preview, a reference re-read first so Neovim never edits a stale copy. */
  const openPreview = async (attachment: Attachment) => {
    if (attachment.vaultPath) {
      const reads = await readReferences([attachment.vaultPath], attachReference)
      replaceNamed(attachment.name, (a) => withReferenceRead(a, reads))
    }
    setPreviewName(attachment.name)
  }

  return {
    attachments,
    uploadingNames,
    add,
    remove,
    clear,
    upload,
    /** The first uploaded PDF awaiting the choice whether MinerU extracts its text, null when none does. */
    extractionChoice: attachments.find((a) => unchosen.has(a.name)) ?? null,
    chooseExtraction,
    // Resolved each render so the window follows edits and closes once its attachment is removed.
    preview: attachments.find((a) => a.name === previewName) ?? null,
    openPreview,
    closePreview: () => setPreviewName(null),
    /** Save an edit of the previewed attachment, undefined while none is open. */
    editPreview: previewName == null ? undefined : (content: string) => edit(previewName, content),
  }
}
