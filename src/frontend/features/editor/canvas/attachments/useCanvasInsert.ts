// Everything that puts new content on a canvas: pages, image frames, attachment windows and pasted images.
"use client"

import { useEventListener } from "@/hooks/useEventListener"
import { attachmentTraits } from "@/lib/domain/canvasAttachments"
import { A4_WIDTH, FALLBACK_ASPECT, canvasEntityId, emptyCanvasDoc, type CanvasAttachment, type CanvasDocument } from "@/lib/domain/canvasDocument"
import { writeBinaryDocument } from "@/lib/client"
import type { BeginCanvasAction } from "../canvasFailures"

const PAGE_GAP = 40
const DEFAULT_IMAGE_WIDTH = 400 // canvas units

type OwnFields<A> = A extends CanvasAttachment ? Omit<A, "id" | "x" | "y" | "width" | "height"> : never
type NewAttachment = OwnFields<CanvasAttachment>

interface CanvasInsertOptions {
  liveRef: { readonly current: { doc: CanvasDocument } }
  commit: (next: CanvasDocument) => void
  pointAtCenter: (width: number, aspect: number) => { cx: number; cy: number }
  slug?: string
  depth: number
  isTabActive: boolean
  isPasteTarget: (target: EventTarget | null) => boolean
  beginAction: BeginCanvasAction
}

export function useCanvasInsert({ liveRef, commit, pointAtCenter, slug, depth, isTabActive, isPasteTarget, beginAction }: CanvasInsertOptions) {
  const addPage = () => {
    const doc = liveRef.current.doc
    const pages = doc.frames.filter((f) => f.kind === "page")
    const last = pages[pages.length - 1]
    const newX = last ? last.x + last.width + PAGE_GAP : 0
    commit({ ...doc, frames: [...doc.frames, { id: canvasEntityId(), kind: "page", x: newX, y: last?.y ?? 0, width: A4_WIDTH }] })
  }

  const addImageFrameAt = (path: string, x: number, y: number) => {
    const doc = liveRef.current.doc
    commit({ ...doc, frames: [...doc.frames, { id: canvasEntityId(), kind: "image", x, y, width: DEFAULT_IMAGE_WIDTH, path }] })
  }

  const addImage = (path: string) => {
    const { cx, cy } = pointAtCenter(DEFAULT_IMAGE_WIDTH, FALLBACK_ASPECT)
    addImageFrameAt(path, cx, cy)
  }

  /** A window of its kind's default size, centered in the view. */
  const insertAttachment = (fields: NewAttachment) => {
    const doc = liveRef.current.doc
    const size = attachmentTraits[fields.kind].defaultSize
    const { cx, cy } = pointAtCenter(size.width, "height" in size ? size.height / size.width : size.aspect)
    const attachment: CanvasAttachment = { id: canvasEntityId(), ...fields, ...("height" in size && { height: size.height }), x: cx, y: cy, width: size.width }
    commit({ ...doc, attachments: [...doc.attachments, attachment] })
  }

  /** Inserts a file's window unless the canvas already holds that file. */
  const insertFileOnce = (fields: NewAttachment & { path: string }) => {
    if (liveRef.current.doc.attachments.some((a) => a.path === fields.path)) return
    insertAttachment(fields)
  }

  const addPdf = (path: string) => insertFileOnce({ kind: "pdf", path })

  const addNewCanvas = () => insertAttachment({ kind: "canvas", canvas: emptyCanvasDoc() })

  const addCanvasFile = (path: string) => insertFileOnce({ kind: "canvas", path })

  // Several windows on a project's one architecture are intended: each browses its own part
  const addArchitecture = () => {
    if (!slug) return
    insertAttachment({ kind: "architecture-graph", path: `graph/${slug}/` })
  }

  const addDocument = (path: string) => insertFileOnce({ kind: "document", path })

  const uploadPastedImage = async (blob: Blob, mime: string, x: number, y: number) => {
    if (!slug) return
    const name = `pasted-${Date.now()}.${mime.split("/")[1] || "png"}`
    const report = beginAction("canvas")
    try {
      const stored = await writeBinaryDocument(slug, name, blob)
      addImageFrameAt(stored.path, x, y)
      report.succeeded()
    } catch (cause) {
      report.failed("Could not store the pasted image", cause)
    }
  }

  useEventListener("window", "paste", (e) => {
    if (e.defaultPrevented) return // another field, such as the chat composer, already took it
    // Every canvas listens on `window`: only the outermost one of the frontmost tab may act
    if (!isTabActive || !slug || depth > 0 || !isPasteTarget(e.target)) return
    for (const item of e.clipboardData?.items ?? []) {
      if (!item.type.startsWith("image/")) continue
      e.preventDefault()
      const blob = item.getAsFile()
      if (!blob) continue
      const { cx, cy } = pointAtCenter(DEFAULT_IMAGE_WIDTH, FALLBACK_ASPECT)
      void uploadPastedImage(blob, item.type, cx, cy)
      return
    }
  })

  return { addPage, addImage, addPdf, addNewCanvas, addCanvasFile, addArchitecture, addDocument }
}
