// The attachments of a sent chat message: image tiles and file chips, each with a hover preview.
// - An image whose bytes are gone shows the shared missing state (`MissingFile`) in its tile, which stays clickable
"use client"

import { memo } from "react"
import { Image as ImageIcon, File } from "lucide-react"
import { mediaSource } from "@/lib/client"
import { MissingFile, useLoadFailure } from "@/components/content/MissingFile"
import { cn } from "@/lib/utils"
import { isImageAttachment } from "@/features/conversation/attachments"
import type { Attachment } from "@/lib/domain/types"
import { AttachmentIcon } from "@/features/conversation/preview/AttachmentView"
import { useAttachmentHoverCard } from "@/features/conversation/preview/AttachmentHoverCard"
import { useAttachmentLabel } from "@/features/conversation/useAttachmentLabel"

interface MessageAttachmentsProps {
  attachments: Attachment[]
  onClick: (attachment: Attachment) => void
}

const TILE_FONT_PX = 10

/** Image preview filling its tile, an icon while the attachment has no URL. */
function ImageThumbnail({ attachment }: { attachment: Attachment }) {
  const source = attachment.thumbUrl ?? mediaSource(attachment.url)
  const { hasFailed, onError } = useLoadFailure(source)
  if (hasFailed) return <MissingFile name={attachment.name} fontSize={TILE_FONT_PX} />
  if (!attachment.url) return <ImageIcon className="h-4 w-4 text-ink-faint" />
  return (
    // eslint-disable-next-line @next/next/no-img-element -- attachment URLs are blob/data/backend URLs, not optimizable by next/image
    <img
      src={source}
      alt={attachment.name}
      loading="lazy"
      draggable={false}
      onError={onError}
      className="h-full w-full object-cover"
    />
  )
}

// The card renders beside its anchor, not inside: React events bubble through portals, so a press in the card would reach the button.
function MessageAttachment({ attachment, onClick }: { attachment: Attachment; onClick: (attachment: Attachment) => void }) {
  const hover = useAttachmentHoverCard(attachment)
  const label = useAttachmentLabel(attachment)
  return (
    <>
      {isImageAttachment(attachment) ? (
        <button
          aria-label={label}
          onClick={() => onClick(attachment)}
          {...hover.anchorProps}
          className={cn(
            "flex h-20 w-20 items-center justify-center overflow-hidden rounded-lg border bg-surface-elevated/30 transition-opacity",
            attachment.active ? "border-divider-strong/50" : "border-divider/40 opacity-50 hover:opacity-80",
          )}
        >
          <ImageThumbnail attachment={attachment} />
        </button>
      ) : (
        <button
          onClick={() => onClick(attachment)}
          {...hover.anchorProps}
          className={cn(
            "inline-flex items-center gap-1.5 rounded-lg border px-2 py-1 text-xs transition-colors",
            attachment.active
              ? "border-divider-strong/50 bg-surface-elevated/30 text-ink-muted hover:bg-hover hover:text-ink"
              : "border-divider/40 bg-surface-elevated/15 text-ink-faint hover:bg-hover hover:text-ink-subtle",
          )}
        >
          <AttachmentIcon mime={attachment.mime} generic={File} size="h-3 w-3" />
          <span className="max-w-[140px] truncate">{label}</span>
        </button>
      )}
      {hover.card}
    </>
  )
}

function MessageAttachmentsInner({ attachments, onClick }: MessageAttachmentsProps) {
  if (attachments.length === 0) return null

  return (
    <div className="flex flex-wrap gap-1.5 mt-2">
      {attachments.map((attachment) => <MessageAttachment key={attachment.name} attachment={attachment} onClick={onClick} />)}
    </div>
  )
}

export const MessageAttachments = memo(MessageAttachmentsInner)