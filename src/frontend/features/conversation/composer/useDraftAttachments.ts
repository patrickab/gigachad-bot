// The composer's draft attachments: uploads in flight, intake of files and references, removal and preview.
// - Chips, removal and preview tell attachments apart by name, so every intake goes through `withAttached`, which keeps names unique
// - The chat backend finds an upload by its stored name, so a file reference gives way to an upload
"use client"

import { useCallback, useRef, useState } from "react"
import { uploadFile, attachReference, objectUrlOf, releaseObjectUrl } from "@/lib/client"
import { attachmentText, readReferences, saveAttachmentEdit, withReferenceRead } from "@/features/conversation/attachments"
import type { Attachment } from "@/lib/domain/types"
import { describeError } from "@/lib/utils"

/** Stores a file and resolves to its attachment. */
export type StoreFile = (file: File) => Promise<Attachment>

/** A file on its way to the backend, shown from the local file until its attachment replaces it. */
export interface PendingUpload {
  id: number
  attachment: Attachment
}

/** `name`, or `stem (N).ext` with the first free N from 2 when one of `attachments` has it. */
function freeName(name: string, attachments: Attachment[]): string {
  const takenNames = new Set(attachments.map((attachment) => attachment.name))
  const extension = /(?<=.)\.[^.]*$/.exec(name)?.[0] ?? ""
  const stem = name.slice(0, name.length - extension.length)
  let candidate = name
  for (let number = 2; takenNames.has(candidate); number++) candidate = `${stem} (${number})${extension}`
  return candidate
}

/** `attachments` followed by `added`, one of the two renamed when its name is taken: uploads are numbered per conversation, so one from elsewhere can share it. */
function withAttached(attachments: Attachment[], added: Attachment): Attachment[] {
  const holder = attachments.find(({ name }) => name === added.name)
  const doesHolderGiveWay = holder?.vaultPath && !added.vaultPath
  if (!doesHolderGiveWay) return [...attachments, { ...added, name: freeName(added.name, attachments) }]
  const renamedHolder = { ...holder, name: freeName(holder.name, attachments) }
  return [...attachments.map((attachment) => attachment === holder ? renamedHolder : attachment), added]
}

/** The composer's draft attachments: uploads in flight, intake, removal, and the full preview of one of them. */
export function useDraftAttachments(chatId: string, slug: string | null) {
  const [attachments, setAttachments] = useState<Attachment[]>([])
  const [pendingUploads, setPendingUploads] = useState<PendingUpload[]>([])
  const [uploadError, setUploadError] = useState<string | null>(null)
  const nextUploadId = useRef(0)
  /** Uploads removed before they finished, their attachment is dropped on arrival. */
  const cancelledUploads = useRef(new Set<number>())
  // Name of the draft attachment whose full preview is open. Earlier messages' chips open the chat's preview.
  const [previewName, setPreviewName] = useState<string | null>(null)
  // Uploaded PDFs whose MinerU extraction the user has not yet accepted or declined.
  const [unchosen, setUnchosen] = useState<ReadonlySet<string>>(new Set())

  const replaceNamed = (name: string, update: (attachment: Attachment) => Attachment) =>
    setAttachments((prev) => prev.map((a) => a.name === name ? update(a) : a))

  /** Add `attachment`, replacing the draft's copy of the same file (`url`), which keeps its name. */
  const add = useCallback((attachment: Attachment) => setAttachments((prev) => {
    const isAttached = prev.some(({ url }) => url === attachment.url)
    if (!isAttached) return withAttached(prev, attachment)
    return prev.map((a) => a.url === attachment.url ? { ...attachment, name: a.name } : a)
  }), [])
  const remove = useCallback((name: string) => setAttachments((prev) => prev.filter((a) => a.name !== name)), [])
  const clear = useCallback(() => setAttachments([]), [])

  /** Store `file` (by default as an upload of the chat) and append it, listed as pending under `name` meanwhile. A failure attaches nothing and sets `uploadError`. */
  const upload = useCallback((file: File, name: string, store: StoreFile = (stored) => uploadFile(chatId, stored, slug)) => {
    const id = nextUploadId.current++
    setUploadError(null)
    setPendingUploads((prev) => [...prev, { id, attachment: { name, mime: file.type, url: objectUrlOf(file), active: true } }])
    /** End the upload, unless it was removed meanwhile: then `apply` is skipped. */
    const settle = (apply: () => void) => {
      if (!cancelledUploads.current.delete(id)) apply()
      setPendingUploads((prev) => prev.filter((pending) => pending.id !== id))
      releaseObjectUrl(file)
    }
    store(file).then(
      (att) => settle(() => {
        setAttachments((prev) => withAttached(prev, att))
        if (att.mime === "application/pdf") setUnchosen((prev) => new Set(prev).add(att.name))
      }),
      (reason: unknown) => settle(() => setUploadError(`Could not upload ${name}: ${describeError(reason)}`)),
    )
  }, [chatId, slug])

  const cancelUpload = useCallback((id: number) => {
    cancelledUploads.current.add(id)
    setPendingUploads((prev) => prev.filter((upload) => upload.id !== id))
  }, [])

  /** Settle the PDF `name`'s choice: a MinerU extraction at send (`extract`), or no text at all. */
  const chooseExtraction = useCallback((name: string, extract: boolean) => {
    setUnchosen((prev) => { const next = new Set(prev); next.delete(name); return next })
    if (!extract) setAttachments((prev) => prev.map((a) => a.name === name ? { ...a, noExtract: true } : a))
  }, [])

  const edit = async (name: string, content: string, base?: string) => {
    const attachment = attachments.find((a) => a.name === name)
    if (!attachment) return
    const saved = await saveAttachmentEdit(attachment, content, base)
    replaceNamed(name, () => saved)
    return attachmentText(saved)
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
    pendingUploads,
    cancelUpload,
    uploadError,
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
    editPreview: previewName == null ? undefined : (content: string, base?: string) => edit(previewName, content, base),
  }
}
