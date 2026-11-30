"use client"

import { useLayoutEffect, useRef, type ClipboardEvent, type ComponentProps, type KeyboardEvent, type ReactNode, type RefObject } from "react"
import { ArrowUp, Loader2, Mic, Square } from "lucide-react"
import { useSpeechInput } from "@/hooks/useSpeechInput"
import { cn } from "@/lib/utils"

/** Round icon button of the composer's action row, e.g. its "+" and tools menus. */
export const COMPOSER_ICON_BUTTON = "rounded-full p-1.5 text-ink-faint transition-colors hover:bg-surface-elevated hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted disabled:opacity-30"
/** Send and stop share one circle: raised surface when actionable, outlined when not. */
const SEND_BUTTON = "ml-1.5 flex h-8 w-8 items-center justify-center rounded-full border transition-all duration-200 focus-visible:outline focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-ink-muted"
const SEND_READY = "border-divider bg-surface-elevated text-ink hover:border-divider-strong active:scale-[0.96]"
const SEND_IDLE = "border-divider/50 text-ink-faint"

/** The composer's card around its textarea and action row. */
export const COMPOSER_CARD_CLASS = "relative z-20 rounded-2xl border border-divider/50 px-4 pb-2.5 pt-3.5 transition-all duration-300 bg-surface shadow-[var(--shadow-md),var(--inner-highlight)] focus-within:border-divider focus-within:shadow-[var(--shadow-md),var(--inner-highlight-strong)]"

/** Class of the composer's send/stop circle, raised when `ready`. */
function composerSendButton(ready: boolean): string {
  return cn(SEND_BUTTON, ready ? SEND_READY : SEND_IDLE)
}
const MAX_TEXTAREA_HEIGHT_PX = 200

/**
 * Message card: growing textarea over an action row with dictation and send/stop.
 *
 * - Enter submits, Shift+Enter adds a line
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
  onPaste?: (event: ClipboardEvent<HTMLTextAreaElement>) => void
  leading?: ReactNode
  children?: ReactNode
}) {
  const textarea = useRef<HTMLTextAreaElement>(null)
  const sendable = canSend && !disabled

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key !== "Enter" || event.shiftKey || isStreaming || busy) return
    event.preventDefault()
    if (sendable) onSubmit()
  }

  return (
    <div className={COMPOSER_CARD_CLASS}>
      {children}
      <ComposerTextarea
        ref={textarea}
        aria-label={label}
        value={value}
        onChange={(event) => onValueChange(event.target.value)}
        onKeyDown={handleKeyDown}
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

/** Fit `element`'s height to its text up to the cap, recording the width it was fitted at. Reset first so scrollHeight can shrink */
function fitTextarea(element: HTMLTextAreaElement, fittedWidth: { current: number }) {
  fittedWidth.current = element.clientWidth
  element.style.height = "0"
  element.style.height = `${Math.min(element.scrollHeight, MAX_TEXTAREA_HEIGHT_PX)}px`
}

/** One-line textarea that grows with its text up to a cap and refits when its width changes, e.g. a side panel springing open. */
export function ComposerTextarea({ ref, ...props }: ComponentProps<"textarea"> & { ref: RefObject<HTMLTextAreaElement | null> }) {
  const fittedWidth = useRef(-1)
  useLayoutEffect(() => {
    if (ref.current) fitTextarea(ref.current, fittedWidth)
  }, [props.value, ref])
  useLayoutEffect(() => {
    const element = ref.current
    if (!element || typeof ResizeObserver === "undefined") return
    // Height changes from the fit itself must not refit
    const observer = new ResizeObserver(() => { if (element.clientWidth !== fittedWidth.current) fitTextarea(element, fittedWidth) })
    observer.observe(element)
    return () => observer.disconnect()
  }, [ref])

  return (
    <textarea
      ref={ref}
      rows={1}
      {...props}
      spellCheck={false}
      autoCorrect="off"
      autoCapitalize="off"
      data-gramm="false"
      data-gramm_editor="false"
      data-enable-grammarly="false"
      className="w-full resize-none bg-transparent text-sm leading-6 text-ink-muted placeholder:text-ink-faint outline-none"
    />
  )
}

/** Dictation toggle that writes into `value`. */
export function ComposerMicButton({ value, onValueChange, disabled }: { value: string; onValueChange: (value: string) => void; disabled?: boolean }) {
  const { isListening, toggleListening } = useSpeechInput(value, onValueChange)
  return (
    <button aria-label={isListening ? "Stop listening" : "Start listening"}
      onClick={toggleListening}
      disabled={disabled}
      className={cn(COMPOSER_ICON_BUTTON, isListening && "bg-danger-soft text-danger hover:bg-danger-soft hover:text-danger")}
    >
      <Mic className={cn("h-4 w-4", isListening && "animate-pulse")} />
    </button>
  )
}

/** Stop while streaming, a spinner while `busy`, send otherwise; `ready` already includes "not disabled". */
export function ComposerSendButton({ isStreaming, busy, ready, onStop, onSend }: { isStreaming?: boolean; busy?: boolean; ready: boolean; onStop?: () => void; onSend: () => void }) {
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
    <button aria-label="Send message" onClick={onSend} disabled={!ready} className={composerSendButton(ready)}>
      <ArrowUp className="h-4 w-4" />
    </button>
  )
}
