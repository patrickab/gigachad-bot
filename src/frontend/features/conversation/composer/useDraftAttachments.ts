// The files a composer sends along: uploads, references and their previews, kept with the conversation's draft.
// An upload still running is lost when the page closes.
"use client"

import { useCallback, useLayoutEffect, useRef, useState } from "react"
import { uploadFile, attachReference, objectUrlOf, releaseObjectUrl } from "@/lib/client"
import { attachmentText, isImageAttachment, readReferences, saveAttachmentEdit, withReferenceRead } from "@/features/conversation/attachments"
import type { Attachment } from "@/lib/domain/types"
import { createDraftStore, useDraftValue } from "@/lib/draftStore"
import { describeError } from "@/lib/utils"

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

/** `attachments` followed by `added`, one of the two renamed when they share a name, by which chips are told apart. */
function withAttached(attachments: Attachment[], added: Attachment): Attachment[] {
  const holder = attachments.find(({ name }) => name === added.name)
  // The chat backend finds an upload by its stored name, so a reference gives way to it
  const doesHolderGiveWay = holder?.vaultPath && !added.vaultPath
  if (!doesHolderGiveWay) return [...attachments, { ...added, name: freeName(added.name, attachments) }]
  const renamedHolder = { ...holder, name: freeName(holder.name, attachments) }
  return [...attachments.map((attachment) => attachment === holder ? renamedHolder : attachment), added]
}

/** `attachments` with `added`, which replaces the copy of the same file (`url`) and takes over its name. */
function withFile(attachments: Attachment[], added: Attachment): Attachment[] {
  const isAttached = attachments.some(({ url }) => url === added.url)
  if (!isAttached) return withAttached(attachments, added)
  return attachments.map((a) => a.url === added.url ? { ...added, name: a.name } : a)
}

interface DraftFiles {
  attachments: Attachment[]
  /** Urls of the uploaded PDFs whose MinerU extraction the user has not yet accepted or declined. */
  unchosen: string[]
}

const NO_FILES: DraftFiles = { attachments: [], unchosen: [] }

const fileStore = createDraftStore<DraftFiles>({
  storagePrefix: "gigachad:attachments:",
  empty: NO_FILES,
  isEmpty: ({ attachments }) => attachments.length === 0,
  parse: parseFiles,
  serialize: (files) => JSON.stringify(files),
})

function parseFiles(stored: string): DraftFiles {
  try {
    const { attachments, unchosen } = JSON.parse(stored) as Partial<DraftFiles>
    return Array.isArray(attachments) && Array.isArray(unchosen) ? { attachments, unchosen } : NO_FILES
  } catch {
    return NO_FILES
  }
}

function updateAttachments(key: string, update: (attachments: Attachment[]) => Attachment[]): void {
  const files = fileStore.read(key)
  fileStore.write(key, { ...files, attachments: update(files.attachments) })
}

/** Add `attachment`, replacing the draft's copy of the same file (`url`), which keeps its name. */
export function addDraftAttachment(draftKey: string, attachment: Attachment): void {
  updateAttachments(draftKey, (prev) => withFile(prev, attachment))
}

export function clearDraftAttachments(draftKey: string): void {
  if (fileStore.read(draftKey).attachments.length > 0) fileStore.write(draftKey, NO_FILES)
}

/** Move the draft attachments of `from` behind those of `to`, dropping what `fitting` leaves out. */
export function moveDraftAttachments(from: string, to: string, fitting: (attachments: Attachment[]) => Attachment[] = (all) => all): void {
  const moved = fileStore.read(from)
  if (from === to || moved.attachments.length === 0) return
  const target = fileStore.read(to)
  fileStore.write(to, {
    attachments: fitting(moved.attachments).reduce(withFile, target.attachments),
    unchosen: [...new Set([...target.unchosen, ...moved.unchosen])],
  })
  fileStore.write(from, NO_FILES)
}

/**
 * The attachments of the composer of `draftKey`, with their uploads and the preview of one of them; null keeps them in memory only.
 * `onDiscard` (a stable function) gets each stored attachment the user removes, or whose upload he cancelled.
 */
export function useDraftAttachments(chatId: string, slug: string | null, draftKey: string | null, onDiscard?: (attachment: Attachment) => void) {
  const { key, value: { attachments, unchosen } } = useDraftValue(fileStore, draftKey)
  // A new chat may get its file, and so another key, while an upload runs
  const currentKey = useRef(key)
  useLayoutEffect(() => { currentKey.current = key }, [key])
  const [pendingUploads, setPendingUploads] = useState<PendingUpload[]>([])
  const [uploadError, setUploadError] = useState<string | null>(null)
  const nextUploadId = useRef(0)
  const cancelledUploads = useRef(new Set<number>())
  const [previewName, setPreviewName] = useState<string | null>(null)

  const replaceNamed = (name: string, update: (attachment: Attachment) => Attachment) =>
    updateAttachments(key, (prev) => prev.map((a) => a.name === name ? update(a) : a))

  const add = useCallback((attachment: Attachment) => addDraftAttachment(key, attachment), [key])
  const remove = (name: string) => {
    const removed = fileStore.read(key).attachments.find((a) => a.name === name)
    updateAttachments(key, (prev) => prev.filter((a) => a !== removed))
    if (removed) onDiscard?.(removed)
  }
  const clear = () => clearDraftAttachments(key)
  /** Put `sent` back before the files attached since. */
  const restore = (sent: Attachment[]) => updateAttachments(key, (since) => since.reduce(withFile, sent))

  /** Store `file` (by default as an upload of the chat) and attach it, listed as pending under `name` meanwhile. */
  const upload = useCallback((file: File, name: string, store: StoreFile = (stored) => uploadFile(chatId, stored, slug)) => {
    const id = nextUploadId.current++
    setUploadError(null)
    setPendingUploads((prev) => [...prev, { id, attachment: { name, mime: file.type, url: objectUrlOf(file), active: true } }])
    const settle = (apply: () => void, onCancelled?: () => void) => {
      if (cancelledUploads.current.delete(id)) onCancelled?.()
      else apply()
      setPendingUploads((prev) => prev.filter((pending) => pending.id !== id))
      releaseObjectUrl(file)
    }
    store(file).then(
      (att) => settle(() => {
        const files = fileStore.read(currentKey.current)
        const isPdf = att.mime === "application/pdf"
        fileStore.write(currentKey.current, {
          attachments: withAttached(files.attachments, att),
          unchosen: isPdf ? [...files.unchosen, att.url] : files.unchosen,
        })
      }, () => onDiscard?.(att)),
      (reason: unknown) => settle(() => setUploadError(`Could not upload ${name}: ${describeError(reason)}`)),
    )
  }, [chatId, slug, onDiscard])

  const cancelUpload = (id: number) => {
    cancelledUploads.current.add(id)
    setPendingUploads((prev) => prev.filter((upload) => upload.id !== id))
  }

  /** Settle the PDF `name`'s choice: a MinerU extraction at send (`extract`), or no text at all. */
  const chooseExtraction = (name: string, extract: boolean) => {
    const files = fileStore.read(key)
    const chosen = files.attachments.find((a) => a.name === name)
    if (!chosen) return
    fileStore.write(key, {
      attachments: extract ? files.attachments : files.attachments.map((a) => a === chosen ? { ...a, noExtract: true } : a),
      unchosen: files.unchosen.filter((url) => url !== chosen.url),
    })
  }

  const edit = async (name: string, content: string, base?: string) => {
    const attachment = attachments.find((a) => a.name === name)
    if (!attachment) return
    const saved = await saveAttachmentEdit(attachment, content, base)
    replaceNamed(name, () => saved)
    return attachmentText(saved)
  }

  /** Open the preview of `attachment`; a reference is read again first, so that no stale copy is edited. */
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
    restore,
    upload,
    /** The first uploaded PDF awaiting the choice whether MinerU extracts its text, null when none does. */
    extractionChoice: attachments.find((a) => unchosen.includes(a.url)) ?? null,
    chooseExtraction,
    preview: attachments.find((a) => a.name === previewName) ?? null,
    openPreview,
    // Selects at once, unlike `openPreview`: an image is never edited, and a later read would undo further presses
    imageBrowsing: { images: attachments.filter(isImageAttachment), onSelect: (image: Attachment) => setPreviewName(image.name) },
    closePreview: () => setPreviewName(null),
    /** Save an edit of the previewed attachment, undefined while none is open. */
    editPreview: previewName == null ? undefined : (content: string, base?: string) => edit(previewName, content, base),
  }
}
