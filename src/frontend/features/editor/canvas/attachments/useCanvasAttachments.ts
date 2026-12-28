// The placed frames and attachment windows of one canvas: sizes, fullscreen, edits, removal and following their files.
"use client"

import { useCallback, useEffect, useState } from "react"
import { onFileMove, onFileRemoval, renameDocument } from "@/lib/client"
import { baseName, isInside } from "@/lib/paths"
import { attachmentTraits } from "@/lib/domain/canvasAttachments"
import { A4_ASPECT, FALLBACK_ASPECT, omitKey, type AttachmentPatch, type CanvasAttachment, type CanvasDocument, type CanvasFrame } from "@/lib/domain/canvasDocument"
import type { BeginCanvasAction, CanvasActionPlace } from "../canvasFailures"

interface CanvasAttachmentsOptions {
  liveRef: { readonly current: { doc: CanvasDocument } }
  commit: (next: CanvasDocument) => void
  applyChange: (next: CanvasDocument) => void
  applyOutsideChange: (next: CanvasDocument) => void
  slug?: string
  isGuest: boolean
  beginAction: BeginCanvasAction
}

/** `follow` maps every file path, null drops the entity. The same array when nothing changed. */
function followPaths<Entity extends { path?: string }>(entities: Entity[], follow: (path: string) => string | null): Entity[] {
  let hasChanged = false
  const followed = entities.flatMap((entity) => {
    const path = entity.path && follow(entity.path)
    if (path === entity.path) return [entity]
    hasChanged = true
    return path ? [{ ...entity, path }] : []
  })
  return hasChanged ? followed : entities
}

export function useCanvasAttachments({ liveRef, commit, applyChange, applyOutsideChange, slug, isGuest, beginAction }: CanvasAttachmentsOptions) {
  // Height / width of image frames and PDF windows by id, as measured
  const [aspects, setAspects] = useState<Record<string, number>>({})
  const setAspect = useCallback((id: string, r: number) => {
    setAspects((prev) => (Math.abs((prev[id] ?? 0) - r) < 0.001 ? prev : { ...prev, [id]: r }))
  }, [])
  const aspectOf = (id: string) => aspects[id] ?? FALLBACK_ASPECT
  const frameAspect = (f: CanvasFrame) => f.kind === "page" ? A4_ASPECT : aspectOf(f.id)

  const removeEntity = useCallback((collection: "frames" | "attachments", id: string) => {
    const cur = liveRef.current.doc
    commit({ ...cur, [collection]: cur[collection].filter((entity) => entity.id !== id) })
    setAspects((prev) => omitKey(prev, id))
  }, [liveRef, commit])
  const removeFrame = useCallback((id: string) => removeEntity("frames", id), [removeEntity])

  const [fullscreenId, setFullscreenId] = useState<string | null>(null)
  const toggleFullscreen = useCallback((id: string) => setFullscreenId((current) => (current === id ? null : id)), [])

  const removeAttachment = useCallback((id: string) => {
    removeEntity("attachments", id)
    setFullscreenId((fullscreen) => (fullscreen === id ? null : fullscreen))
  }, [removeEntity])

  /** Nothing is written when `edit` hands the attachments back unchanged. */
  const editAttachments = useCallback((edit: (all: CanvasAttachment[]) => CanvasAttachment[]) => {
    const cur = liveRef.current.doc
    const attachments = edit(cur.attachments)
    if (attachments !== cur.attachments) applyChange({ ...cur, attachments })
  }, [liveRef, applyChange])

  // Patches add no undo step: they are navigation and titles, or a nested canvas's drawing, which has its own undo
  const patchAttachment = useCallback((id: string, patch: AttachmentPatch) => editAttachments((all) => {
    const attachment: Record<string, unknown> | undefined = all.find((a) => a.id === id)
    if (!attachment || Object.entries(patch).every(([key, value]) => attachment[key] === value)) return all
    return all.map((a) => a.id === id ? { ...a, ...patch } : a)
  }), [editAttachments])

  /** A refusal is told at `place` and resolves to null. */
  const renameFile = useCallback(async (place: CanvasActionPlace, path: string, name: string) => {
    const report = beginAction(place)
    try {
      const renamed = await renameDocument(slug ?? "", path, name)
      report.succeeded()
      return renamed
    } catch (cause) {
      report.failed(`Could not rename ${baseName(path)} to ${name}`, cause)
      return null
    }
  }, [slug, beginAction])
  const renameFromMenu = useCallback((path: string, name: string) => { void renameFile("add-menu", path, name) }, [renameFile])

  const retitleAttachment = useCallback(async (id: string, nextTitle: string) => {
    const attachment = liveRef.current.doc.attachments.find((a) => a.id === id)
    const title = nextTitle.trim()
    if (!attachment || !title || attachment.title === title) return
    if (!attachment.path || !attachmentTraits[attachment.kind].renamesFile) { patchAttachment(id, { title }); return }
    const renamed = await renameFile({ attachmentId: id }, attachment.path, title)
    if (renamed) patchAttachment(id, { path: renamed.path, title })
  }, [liveRef, patchAttachment, renameFile])

  // For the add menu: a mounted file that is only unlinked is announced by no file event
  const dropDeletedDocument = useCallback((path: string) => {
    const gone = liveRef.current.doc.attachments.filter((a) => a.path === path).map((a) => a.id)
    if (gone.length === 0) return
    editAttachments((all) => all.filter((a) => a.path !== path))
    setFullscreenId((id) => (id && gone.includes(id) ? null : id))
  }, [liveRef, editAttachments])

  useEffect(() => {
    // Hearing other devices needs the owner's change feed, which refuses a guest
    if (isGuest) return
    const followFiles = (follow: (path: string) => string | null) => {
      const cur = liveRef.current.doc
      const frames = followPaths(cur.frames, follow)
      const attachments = followPaths(cur.attachments, follow)
      if (frames !== cur.frames || attachments !== cur.attachments) applyOutsideChange({ ...cur, frames, attachments })
    }
    const stopMoves = onFileMove(({ from, to }) => followFiles((path) => (path === from ? to : path)))
    const stopRemovals = onFileRemoval((removed) => followFiles((path) => (isInside(path, removed) ? null : path)))
    return () => {
      stopMoves()
      stopRemovals()
    }
  }, [isGuest, liveRef, applyOutsideChange])

  return {
    setAspect, aspectOf, frameAspect, removeFrame, removeAttachment, fullscreenId, toggleFullscreen,
    patchAttachment, retitleAttachment, renameFromMenu, dropDeletedDocument,
  }
}
