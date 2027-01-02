// The full preview of a chat attachment: an image in a floating window, which the arrow keys browse on, anything else in
// the tab's file panel.
"use client"

import { useEffect, useId, useState } from "react"
import dynamic from "next/dynamic"
import type { Attachment } from "@/lib/domain/types"
import { mediaSource } from "@/lib/client"
import { FileImage } from "@/components/content/MissingFile"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { useTabActive } from "@/contexts/TabContext"
import { useNeovimSetting, type NeovimSetting } from "@/contexts/SettingsContext"
import { FilePanel } from "@/features/editor/FilePanel"
import { useLeaveOnceSaved } from "@/features/editor/openDocuments"
import { ViewSwitch } from "@/components/ui/ViewSwitch"
import { PDF_MIME, RawAttachment, RenderedAttachment, isMarkdownAttachment, renderableMarkdown, type ContentChange } from "./AttachmentView"
import { useAttachmentLabel } from "@/features/conversation/useAttachmentLabel"
import { isEditableTarget, isKeyOwnedByTarget } from "@/lib/utils"

// Loaded with the first Neovim view: a static import would put the terminal session in the start page's bundle.
const LazyNeovimAttachment = dynamic(
  () => import("./NeovimAttachment").then((m) => ({ default: m.NeovimAttachment })),
  { ssr: false },
)

type PreviewView = "raw" | "rendered" | "neovim"

/** Ways to show `attachment`, the default first; empty when there is nothing to show. */
function viewsOf(attachment: Attachment, neovim: NeovimSetting): PreviewView[] {
  if (/^(image|video)\//.test(attachment.mime)) return ["raw"]
  if (attachment.mime === PDF_MIME) return attachment.parsedMd ? ["raw", "rendered"] : ["raw"]
  if (attachment.content == null) return []
  if (!neovim.available) return ["rendered"]
  return neovim.enabled ? ["neovim", "rendered"] : ["rendered", "neovim"]
}

function viewLabel(view: PreviewView, attachment: Attachment): string {
  if (view === "raw") return attachment.mime === PDF_MIME ? "PDF" : "Image"
  return view === "neovim" ? "Neovim" : "Rendered"
}

function AttachmentPanel({ attachment, onClose, onContentChange }: {
  attachment: Attachment
  onClose: () => void
  onContentChange?: ContentChange
}) {
  const neovim = useNeovimSetting()
  const label = useAttachmentLabel(attachment)
  const views = viewsOf(attachment, neovim)
  // A changed Neovim setting counts for the next preview: another view here would drop unsaved text
  const [chosenView, setView] = useState<PreviewView | null>(views[0] ?? null)
  const view = chosenView && views.includes(chosenView) ? chosenView : views[0]
  const markdown = renderableMarkdown(attachment)
  const editorId = useId()
  const leaveOnceSaved = useLeaveOnceSaved(editorId)
  const viewPicker = views.length > 1 && (
    <ViewSwitch value={view} onChange={(next) => void leaveOnceSaved(() => setView(next))} options={views.map((option) => [option, viewLabel(option, attachment)] as const)} />
  )

  return (
    <FilePanel label={label} onClose={() => void leaveOnceSaved(onClose)} actions={viewPicker}>
      {view === "raw" ? <RawAttachment attachment={attachment} />
        : view === "neovim" && attachment.content != null ? <LazyNeovimAttachment editorId={editorId} attachment={attachment} content={attachment.content} onContentChange={onContentChange} onClose={onClose} />
          : view === "rendered" && markdown != null ? <RenderedAttachment attachment={attachment} markdown={markdown} onContentChange={isMarkdownAttachment(attachment) ? onContentChange : undefined} />
            : <div className="flex flex-1 items-center justify-center text-sm text-ink-subtle">No preview available</div>}
    </FilePanel>
  )
}

/** The images the preview of one of them browses, in the order the arrow keys walk them. */
export interface ImageBrowsing {
  images: readonly Attachment[]
  onSelect: (image: Attachment) => void
}

const ARROW_STEPS: Record<string, number | undefined> = { ArrowLeft: -1, ArrowRight: 1 }

/** The place of `shown` among `images`, -1 when it is none of them. */
function placeAmong(images: readonly Attachment[], shown: Attachment): number {
  const same = images.indexOf(shown)
  // A list built anew holds equal images rather than the same objects
  return same >= 0 ? same : images.findIndex((image) => image.url === shown.url)
}

/** Lets the left and right arrow keys select the neighbour of `shown` while its tab is in front. */
function useArrowBrowsing(shown: Attachment, browsing: ImageBrowsing | undefined) {
  const isTabActive = useTabActive()
  const images = browsing?.images ?? []
  const place = placeAmong(images, shown)

  useEffect(() => {
    if (!isTabActive || !browsing || place < 0) return
    const handleArrow = (event: KeyboardEvent) => {
      const step = ARROW_STEPS[event.key]
      const isShortcut = event.altKey || event.ctrlKey || event.metaKey || event.shiftKey
      const isTypedInto = isEditableTarget(event.target, { includeSelect: true })
      if (step === undefined || isShortcut || isTypedInto || isKeyOwnedByTarget(event)) return
      event.preventDefault()
      event.stopPropagation()
      const neighbour = browsing.images[place + step]
      if (neighbour) browsing.onSelect(neighbour)
    }
    window.addEventListener("keydown", handleArrow, true)
    return () => window.removeEventListener("keydown", handleArrow, true)
  }, [isTabActive, browsing, place])

  return place >= 0 && images.length > 1 ? `${place + 1} / ${images.length}` : null
}

function ImageWindow({ attachment, onClose, browsing }: { attachment: Attachment; onClose: () => void; browsing?: ImageBrowsing }) {
  const label = useAttachmentLabel(attachment)
  const position = useArrowBrowsing(attachment, browsing)
  return (
    <FloatingWindow label={label} onClose={onClose} variant="content">
      <FileImage key={attachment.url} src={mediaSource(attachment.url)} name={attachment.name} missingClassName="px-16 py-10" className="block max-h-[90vh] max-w-[90vw] object-contain" />
      {position && <span className="pointer-events-none absolute bottom-2 left-1/2 -translate-x-1/2 rounded-full bg-card/85 px-2.5 py-0.5 text-xs tabular-nums text-ink-muted">{position}</span>}
    </FloatingWindow>
  )
}

/** Shows `attachment`, nothing while it is null; `onContentChange` stores edits of a text attachment. */
export function AttachmentPreview({ attachment, onClose, onContentChange, browsing }: {
  attachment: Attachment | null
  onClose: () => void
  onContentChange?: ContentChange
  browsing?: ImageBrowsing
}) {
  if (!attachment) return null
  // Not keyed: browsing keeps the one window open
  if (attachment.mime.startsWith("image/")) return <ImageWindow attachment={attachment} onClose={onClose} browsing={browsing} />
  return <AttachmentPanel key={attachment.name} attachment={attachment} onClose={onClose} onContentChange={onContentChange} />
}
