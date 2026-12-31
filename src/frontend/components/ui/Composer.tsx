// The card a message is written in: the draft editor over an action row with dictation and send/stop, whole or as parts.
"use client"

import { type ClipboardEvent, type ReactNode } from "react"
import { ArrowUp, Loader2, Square } from "lucide-react"
import { cn } from "@/lib/utils"
import { ComposerEditor } from "./ComposerEditor"
import { ComposerMicButton } from "./ComposerMicButton"

export { COMPOSER_ICON_BUTTON } from "./ComposerMicButton"

const SEND_BUTTON = "ml-1.5 flex h-8 w-8 items-center justify-center rounded-full border transition-all focus-visible:outline-offset-2"
const SEND_READY = "border-divider bg-hover-strong text-ink hover:border-divider-strong active:scale-[0.96]"
const SEND_IDLE = "border-divider/50 text-ink-faint"

export const COMPOSER_CARD_CLASS = "relative z-20 rounded-3xl border border-composer-line bg-composer px-4 pb-2.5 pt-3.5 shadow-[var(--shadow-composer)]"

function composerSendButton(ready: boolean): string {
  return cn(SEND_BUTTON, ready ? SEND_READY : SEND_IDLE)
}

function sendTooltip(hasFollowUp: boolean, canOpenNext: boolean): string {
  return ["Send: Enter", canOpenNext && "Send and open the next session: Ctrl+Enter", hasFollowUp && "Follow-up: Alt+Enter"].filter(Boolean).join(" · ")
}

/** The whole card. Enter submits while sending is possible, Shift+Enter breaks the line. */
export function Composer({
  value, onValueChange, onSubmit, onStop, label, placeholder, disabled = false, isStreaming = false, busy = false,
  canSend = value.trim().length > 0, onPaste, leading, children,
}: {
  value: string
  onValueChange: (value: string) => void
  onSubmit: () => void
  onStop?: () => void
  label?: string
  placeholder?: string
  disabled?: boolean
  isStreaming?: boolean
  /** Shows a spinner instead of send, e.g. while an attachment is extracted. */
  busy?: boolean
  canSend?: boolean
  /** Runs before the editor's own paste, preventing it takes the paste over. */
  onPaste?: (event: ClipboardEvent<HTMLElement>) => void
  /** Controls at the left of the action row. */
  leading?: ReactNode
  /** Overlays above the draft, e.g. a completion menu. */
  children?: ReactNode
}) {
  const sendable = canSend && !disabled
  const submitByKey = () => {
    if (sendable && !isStreaming && !busy) onSubmit()
  }

  return (
    <div className={COMPOSER_CARD_CLASS}>
      {children}
      <ComposerEditor
        label={label}
        value={value}
        onChange={onValueChange}
        onSubmit={submitByKey}
        onPaste={onPaste}
        disabled={disabled && !isStreaming}
        placeholder={placeholder}
      />
      <div className="mt-2 flex items-center justify-between">
        <div className="-ml-1.5 flex min-w-0 items-center gap-0.5">{leading}</div>
        <div className="flex items-center gap-0.5">
          <ComposerMicButton value={value} onValueChange={onValueChange} disabled={disabled} />
          <ComposerSendButton isStreaming={isStreaming} busy={busy} ready={sendable} onStop={onStop} onSend={onSubmit} />
        </div>
      </div>
    </div>
  )
}

/** Stop while streaming, a spinner while `busy`, else send, which a press reaches only when `ready`. `hasFollowUp` names Alt+Enter in the tooltip, `canOpenNext` Ctrl+Enter. */
export function ComposerSendButton({ isStreaming, busy, ready, hasFollowUp = false, canOpenNext = false, onStop, onSend }: { isStreaming?: boolean; busy?: boolean; ready: boolean; hasFollowUp?: boolean; canOpenNext?: boolean; onStop?: () => void; onSend: () => void }) {
  if (isStreaming) {
    return (
      <button aria-label="Stop generating" onClick={onStop} className={composerSendButton(true)}>
        <Square className="h-3 w-3 fill-current" />
      </button>
    )
  }
  if (busy) {
    return (
      <button aria-label="Extracting attachment" disabled className={composerSendButton(false)}>
        <Loader2 className="h-4 w-4 animate-spin" />
      </button>
    )
  }
  return (
    <button aria-label="Send message" title={sendTooltip(hasFollowUp, canOpenNext)} onClick={onSend} disabled={!ready} className={cn(composerSendButton(ready), ready && "accent-send")}>
      <ArrowUp className="h-4 w-4" />
    </button>
  )
}
