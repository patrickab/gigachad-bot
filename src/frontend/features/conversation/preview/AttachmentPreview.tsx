// The full preview of a chat attachment: an image in a floating window, anything else in the tab's file panel.
// - What each view draws lives in `AttachmentView`; an image whose bytes are gone shows `MissingFile` in its window
"use client"

import { useState } from "react"
import { createPortal } from "react-dom"
import dynamic from "next/dynamic"
import { X } from "lucide-react"
import type { Attachment } from "@/lib/domain/types"
import { mediaSource } from "@/lib/client"
import { FileImage } from "@/components/content/MissingFile"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { useNeovimSetting, type NeovimSetting } from "@/contexts/SettingsContext"
import { useTabActive } from "@/contexts/TabContext"
import { FilePanel } from "@/features/editor/FilePanel"
import { ViewSwitch } from "@/components/ui/ViewSwitch"
import { PDF_MIME, RawAttachment, RenderedAttachment, isMarkdownAttachment, renderableMarkdown, type ContentChange } from "./AttachmentView"
import { useAttachmentLabel } from "@/features/conversation/useAttachmentLabel"

// Loaded with the first Neovim view: a static import would put the terminal session in the start page's bundle.
const LazyNeovimAttachment = dynamic(
  () => import("./NeovimAttachment").then((m) => ({ default: m.NeovimAttachment })),
  { ssr: false },
)

type PreviewView = "raw" | "rendered" | "neovim"

/**
 * Ways to show `attachment`, the first being the default. Empty when there is nothing to show.
 *
 * - Neovim is offered whenever the backend runs it, the device's Neovim preference only makes it the default
 */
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
  const [chosenView, setView] = useState<PreviewView | null>(null)
  const view = chosenView && views.includes(chosenView) ? chosenView : views[0]
  // Neovim edits the attachment's own text, the rendered view shows it as markdown (code fenced by extension).
  const markdown = renderableMarkdown(attachment)
  const viewPicker = views.length > 1 && (
    <ViewSwitch value={view} onChange={setView} options={views.map((option) => [option, viewLabel(option, attachment)] as const)} />
  )

  return (
    <FilePanel label={label} onClose={onClose} actions={viewPicker}>
      {view === "raw" ? <RawAttachment attachment={attachment} />
        : view === "neovim" && attachment.content != null ? <LazyNeovimAttachment attachment={attachment} content={attachment.content} onContentChange={onContentChange} onClose={onClose} />
          : view === "rendered" && markdown != null ? <RenderedAttachment attachment={attachment} markdown={markdown} onContentChange={isMarkdownAttachment(attachment) ? onContentChange : undefined} />
            : <div className="flex flex-1 items-center justify-center text-sm text-ink-subtle">No preview available</div>}
    </FilePanel>
  )
}

/** An image over the chat in a floating window sized to it: backdrop click, Escape or the close button close it. */
function ImageWindow({ attachment, onClose }: { attachment: Attachment; onClose: () => void }) {
  const label = useAttachmentLabel(attachment)
  const isTabActive = useTabActive()
  // In the body: a transcript clips to its column and a canvas lies under the sidebar, both would cut the window off.
  // Out of its tab's element it has to leave with the tab by itself
  if (!isTabActive) return null
  return createPortal(
    <FloatingWindow label={label} onClose={onClose} panelClassName="relative h-auto max-h-[90vh] w-auto max-w-[90vw]">
      <button type="button" aria-label="Close image" onClick={onClose} className="absolute right-2 top-2 rounded-md bg-paper/80 p-1 text-ink-subtle transition-colors hover:bg-surface-elevated hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
        <X className="h-3.5 w-3.5" />
      </button>
      <FileImage src={mediaSource(attachment.url)} name={attachment.name} missingClassName="px-16 py-10" className="block max-h-[90vh] max-w-[90vw] object-contain" />
    </FloatingWindow>,
    document.body,
  )
}

/**
 * Show `attachment`, nothing while it is null: an image in a floating window, anything else in the tab's file panel.
 *
 * - PDFs switch between the PDF and its rendered extraction, when MinerU produced one
 * - Text attachments switch between Neovim (setting on, the default then) and rendered markdown
 * - `onContentChange` stores edits of text attachments: Neovim `:w`, markdown task-list checkboxes
 */
export function AttachmentPreview({ attachment, onClose, onContentChange }: {
  attachment: Attachment | null
  onClose: () => void
  onContentChange?: ContentChange
}) {
  if (!attachment) return null
  if (attachment.mime.startsWith("image/")) return <ImageWindow key={attachment.name} attachment={attachment} onClose={onClose} />
  return <AttachmentPanel key={attachment.name} attachment={attachment} onClose={onClose} onContentChange={onContentChange} />
}
