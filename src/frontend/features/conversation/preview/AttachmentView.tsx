// Attachment previews: the icon, the rendered markdown view and the raw view of images, videos and PDFs.
"use client"

import { FileText, Image as ImageIcon, type LucideIcon } from "lucide-react"
import type { Attachment } from "@/lib/domain/types"
import { mediaSource, rewriteImages } from "@/lib/client"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { LazyPdfViewer } from "@/components/content/LazyPdfViewer"
import { FileImage, FileVideo } from "@/components/content/MissingFile"
import { extOf, kindOf } from "@/lib/paths"
import { ErrorText } from "@/components/ui/ErrorText"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { fenceCode } from "@gigachad/chat-ui"

export const PDF_MIME = "application/pdf"

/** Stores an edited text and answers the stored one when known; a rejection means nothing was saved.
 *  `base` is the text the edit was made from, left out when that is the attachment's present one. */
export type ContentChange = (newContent: string, base?: string) => void | Promise<string | void>

export function isMarkdownAttachment(attachment: Attachment): boolean {
  return kindOf(attachment.name) === "markdown"
}

/** A PDF's extraction, a markdown file as itself, other text as a code block. */
export function renderableMarkdown(attachment: Attachment): string | null {
  if (attachment.mime === PDF_MIME) return attachment.parsedMd ?? null
  if (attachment.content == null) return null
  return isMarkdownAttachment(attachment) ? attachment.content : fenceCode(extOf(attachment.name), attachment.content)
}

/** `size` is the Tailwind height and width pair; `genericMuted` mutes the `generic` icon. */
export function AttachmentIcon({ mime, generic, size, genericMuted = true }: { mime: string; generic: LucideIcon; size: string; genericMuted?: boolean }) {
  const isImage = mime.startsWith("image/")
  const isPdf = mime === PDF_MIME
  const Icon = isImage ? ImageIcon : isPdf ? FileText : generic
  const tone = isImage || isPdf || !genericMuted ? "text-ink" : "text-ink-muted"
  return <Icon className={`${size} ${tone} shrink-0`} />
}

export function RenderedAttachment({ attachment, markdown, onContentChange }: {
  attachment: Attachment
  markdown: string
  onContentChange?: ContentChange
}) {
  const shown = rewriteImages(markdown, attachment.name)
  // A text shown with rewritten image paths is read-only, or they would be saved into it
  const store = shown === markdown ? onContentChange : undefined
  const { run: save, error } = useAsyncAction(async (next: string) => store?.(next), "The edit was not saved")
  return (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <div className="mx-auto max-w-[51rem]">
        <ErrorText className="px-6 pt-4">{error}</ErrorText>
        <LaTeXMarkdown content={shown} padding={24} onContentChange={store && ((next) => { void save(next) })} />
      </div>
    </div>
  )
}

export function RawAttachment({ attachment }: { attachment: Attachment }) {
  if (attachment.mime === PDF_MIME) {
    return <div className="min-h-0 flex-1"><LazyPdfViewer url={attachment.url} /></div>
  }
  if (attachment.mime.startsWith("video/")) {
    return (
      <div className="flex min-h-0 flex-1 items-center justify-center p-6">
        <FileVideo src={mediaSource(attachment.url)} name={attachment.name} controls playsInline aria-label={attachment.name} className="max-h-full max-w-full rounded-lg" />
      </div>
    )
  }
  return (
    <div className="flex min-h-0 flex-1 items-center justify-center overflow-auto p-6">
      <FileImage src={mediaSource(attachment.url)} name={attachment.name} className="max-h-full max-w-full rounded-lg object-contain" />
    </div>
  )
}
