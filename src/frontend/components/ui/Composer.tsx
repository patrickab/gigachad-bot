// The composer card and its parts: the draft editor (`ComposerEditor`) over an action row with dictation and send/stop.
// `Composer` is the whole card (AgentPanel, AssistantChat); `ChatInput` builds its own card from the exported parts.
"use client"

import { type ClipboardEvent, type ReactNode } from "react"
import { ArrowUp, Loader2, Square } from "lucide-react"
import { cn } from "@/lib/utils"
import { ComposerEditor } from "./ComposerEditor"
import { ComposerMicButton } from "./ComposerMicButton"

export { COMPOSER_ICON_BUTTON } from "./ComposerMicButton"

/** Send and stop share one circle: raised surface when actionable, outlined when not. */
const SEND_BUTTON = "ml-1.5 flex h-8 w-8 items-center justify-center rounded-full border transition-all focus-visible:outline focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-ink-muted"
const SEND_READY = "border-divider bg-hover-strong text-ink hover:border-divider-strong active:scale-[0.96]"
const SEND_IDLE = "border-divider/50 text-ink-faint"

/** The composer's card around its draft and action row. It shares the cards' fill and floats over the turns like the running-agents popover: a hairline edge, a top highlight and a strong soft shadow; focus strengthens both. */
export const COMPOSER_CARD_CLASS = "relative z-20 rounded-2xl border border-transparent px-4 pb-2.5 pt-3.5 transition-shadow bg-surface shadow-[var(--shadow-composer)] focus-within:shadow-[var(--shadow-composer)]"

/** Class of the composer's send/stop circle, raised when `ready`. */
function composerSendButton(ready: boolean): string {
  return cn(SEND_BUTTON, ready ? SEND_READY : SEND_IDLE)
}
/** The send button's tooltip, naming the keys that send. */
function sendTooltip(hasFollowUp: boolean): string {
  return hasFollowUp ? "Send: Enter · Follow-up: Alt+Enter" : "Send: Enter"
}

/**
 * Message card: growing draft editor over an action row with dictation and send/stop.
 *
 * - Enter (or Ctrl+Enter, Alt+Enter) submits, Shift+Enter adds a line
 * - `leading` adds action-row controls on the left
 * - `busy` shows a spinner instead of send, e.g. while an attachment is extracted
 * - `canSend` defaults to a non-blank `value`
 * - `children` render at the card's top, for overlays like a completion menu
 */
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
  busy?: boolean
  canSend?: boolean
  /** Runs before the editor's own paste, preventing it takes the paste over. */
  onPaste?: (event: ClipboardEvent<HTMLElement>) => void
  leading?: ReactNode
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

/** Stop while streaming, a spinner while `busy`, send otherwise; `ready` already includes "not disabled". `hasFollowUp` names Alt+Enter in the tooltip. */
export function ComposerSendButton({ isStreaming, busy, ready, hasFollowUp = false, onStop, onSend }: { isStreaming?: boolean; busy?: boolean; ready: boolean; hasFollowUp?: boolean; onStop?: () => void; onSend: () => void }) {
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
    <button aria-label="Send message" title={sendTooltip(hasFollowUp)} onClick={onSend} disabled={!ready} className={cn(composerSendButton(ready), ready && "accent-send")}>
      <ArrowUp className="h-4 w-4" />
    </button>
  )
}
