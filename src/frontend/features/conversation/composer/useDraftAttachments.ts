// The composer's draft attachments: uploads in flight, intake of files and references, removal and preview.
// - Chips, removal and preview tell attachments apart by name, so every intake goes through `withAttached`, which keeps names unique
// - The chat backend finds an upload by its stored name, so a file reference gives way to an upload
// - Kept per conversation in `localStorage` like the draft text, so a reload loses none that finished uploading: the
//   files themselves are on the server. An upload still running dies with the page
"use client"

import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState, useSyncExternalStore } from "react"
import { uploadFile, attachReference, objectUrlOf, releaseObjectUrl } from "@/lib/client"
import { attachmentText, readReferences, saveAttachmentEdit, withReferenceRead } from "@/features/conversation/attachments"
import type { Attachment } from "@/lib/domain/types"
import { readStorageOrMemory, writeStorageOrMemory } from "@/lib/storage"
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

/** `attachments` with `added`, which replaces the copy of the same file (`url`) and takes over its name. */
function withFile(attachments: Attachment[], added: Attachment): Attachment[] {
  const isAttached = attachments.some(({ url }) => url === added.url)
  if (!isAttached) return withAttached(attachments, added)
  return attachments.map((a) => a.url === added.url ? { ...added, name: a.name } : a)
}

/** What a conversation's composer holds besides its text. */
interface DraftFiles {
  attachments: Attachment[]
  /** Urls of the uploaded PDFs whose MinerU extraction the user has not yet accepted or declined. */
  unchosen: string[]
}

const STORAGE_PREFIX = "gigachad:attachments:"
/** Prefix of the keys of composers without a conversation: never persisted, dropped when they unmount. */
const IN_MEMORY_PREFIX = "\0memory:"
const NO_FILES: DraftFiles = { attachments: [], unchosen: [] }

const unkeyedFiles = new Map<string, DraftFiles>()
/** The last parse per key with the text it came from: `useSyncExternalStore` needs a stable snapshot. */
const parsedFiles = new Map<string, { raw: string; files: DraftFiles }>()
const listeners = new Set<() => void>()

function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  window.addEventListener("storage", listener)
  return () => {
    listeners.delete(listener)
    window.removeEventListener("storage", listener)
  }
}

function parseFiles(raw: string): DraftFiles {
  try {
    const { attachments, unchosen } = JSON.parse(raw) as Partial<DraftFiles>
    return Array.isArray(attachments) && Array.isArray(unchosen) ? { attachments, unchosen } : NO_FILES
  } catch {
    return NO_FILES
  }
}

function filesOf(key: string): DraftFiles {
  if (key.startsWith(IN_MEMORY_PREFIX)) return unkeyedFiles.get(key) ?? NO_FILES
  const raw = readStorageOrMemory(`${STORAGE_PREFIX}${key}`)
  if (raw === null) return NO_FILES
  const cached = parsedFiles.get(key)
  if (cached?.raw === raw) return cached.files
  const files = parseFiles(raw)
  parsedFiles.set(key, { raw, files })
  return files
}

function setFiles(key: string, files: DraftFiles): void {
  const isEmpty = files.attachments.length === 0
  if (key.startsWith(IN_MEMORY_PREFIX)) unkeyedFiles.set(key, files)
  else {
    writeStorageOrMemory(`${STORAGE_PREFIX}${key}`, isEmpty ? null : JSON.stringify(files))
    if (isEmpty) parsedFiles.delete(key)
  }
  for (const listener of listeners) listener()
}

function updateAttachments(key: string, update: (attachments: Attachment[]) => Attachment[]): void {
  const files = filesOf(key)
  setFiles(key, { ...files, attachments: update(files.attachments) })
}

/** Drop every draft attachment of `draftKey`. */
export function clearDraftAttachments(draftKey: string): void {
  if (filesOf(draftKey).attachments.length > 0) setFiles(draftKey, NO_FILES)
}

/** Move the draft attachments of `from` behind those of `to`, dropping what `fitting` leaves out. */
export function moveDraftAttachments(from: string, to: string, fitting: (attachments: Attachment[]) => Attachment[] = (all) => all): void {
  const moved = filesOf(from)
  if (from === to || moved.attachments.length === 0) return
  const target = filesOf(to)
  setFiles(to, {
    attachments: fitting(moved.attachments).reduce(withFile, target.attachments),
    unchosen: [...new Set([...target.unchosen, ...moved.unchosen])],
  })
  setFiles(from, NO_FILES)
}

/** The composer's draft attachments: uploads in flight, intake, removal, and the full preview of one of them. `draftKey` is the one of `useComposerDraft`, null keeps them in memory only. */
export function useDraftAttachments(chatId: string, slug: string | null, draftKey: string | null) {
  const instanceId = useId()
  const key = draftKey ?? `${IN_MEMORY_PREFIX}${instanceId}`
  const { attachments, unchosen } = useSyncExternalStore(subscribe, () => filesOf(key), () => NO_FILES)
  useEffect(() => {
    if (key.startsWith(IN_MEMORY_PREFIX)) return () => { unkeyedFiles.delete(key) }
  }, [key])
  /** Where a finished upload goes: a new chat may have got its file, and so another key, meanwhile. */
  const currentKey = useRef(key)
  useLayoutEffect(() => { currentKey.current = key }, [key])
  const [pendingUploads, setPendingUploads] = useState<PendingUpload[]>([])
  const [uploadError, setUploadError] = useState<string | null>(null)
  const nextUploadId = useRef(0)
  /** Uploads removed before they finished, their attachment is dropped on arrival. */
  const cancelledUploads = useRef(new Set<number>())
  // Name of the draft attachment whose full preview is open. Earlier messages' chips open the chat's preview.
  const [previewName, setPreviewName] = useState<string | null>(null)

  const replaceNamed = (name: string, update: (attachment: Attachment) => Attachment) =>
    updateAttachments(key, (prev) => prev.map((a) => a.name === name ? update(a) : a))

  /** Add `attachment`, replacing the draft's copy of the same file (`url`), which keeps its name. */
  const add = useCallback((attachment: Attachment) => updateAttachments(key, (prev) => withFile(prev, attachment)), [key])
  const remove = useCallback((name: string) => updateAttachments(key, (prev) => prev.filter((a) => a.name !== name)), [key])
  const clear = useCallback(() => clearDraftAttachments(key), [key])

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
        const files = filesOf(currentKey.current)
        const isPdf = att.mime === "application/pdf"
        setFiles(currentKey.current, {
          attachments: withAttached(files.attachments, att),
          unchosen: isPdf ? [...files.unchosen, att.url] : files.unchosen,
        })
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
    const files = filesOf(key)
    const chosen = files.attachments.find((a) => a.name === name)
    if (!chosen) return
    setFiles(key, {
      attachments: extract ? files.attachments : files.attachments.map((a) => a === chosen ? { ...a, noExtract: true } : a),
      unchosen: files.unchosen.filter((url) => url !== chosen.url),
    })
  }, [key])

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
    extractionChoice: attachments.find((a) => unchosen.includes(a.url)) ?? null,
    chooseExtraction,
    // Resolved each render so the window follows edits and closes once its attachment is removed.
    preview: attachments.find((a) => a.name === previewName) ?? null,
    openPreview,
    closePreview: () => setPreviewName(null),
    /** Save an edit of the previewed attachment, undefined while none is open. */
    editPreview: previewName == null ? undefined : (content: string, base?: string) => edit(previewName, content, base),
  }
}
