"use client"

import { useLayoutEffect, useRef, type ClipboardEvent, type ComponentProps, type KeyboardEvent, type ReactNode, type RefObject } from "react"
import { ArrowUp, Loader2, Mic, Square } from "lucide-react"
import { useSpeechInput } from "@/hooks/useSpeechInput"
import { cn } from "@/lib/utils"

/** Round icon button of the composer's action row, e.g. its "+" and tools menus. */
export const COMPOSER_ICON_BUTTON = "rounded-full p-1.5 text-ink-faint transition-colors hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted disabled:opacity-30"
/** Send and stop share one circle: raised surface when actionable, outlined when not. */
const SEND_BUTTON = "ml-1.5 flex h-8 w-8 items-center justify-center rounded-full border transition-all focus-visible:outline focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-ink-muted"
const SEND_READY = "border-divider bg-hover-strong text-ink hover:border-divider-strong active:scale-[0.96]"
const SEND_IDLE = "border-divider/50 text-ink-faint"

/** The composer's card around its textarea and action row. It floats over turns of every level, so a hairline edge, not its fill (the middle rung), sets it apart; its depth lifts it and focus deepens the shadow. */
export const COMPOSER_CARD_CLASS = "relative z-20 rounded-2xl border border-divider px-4 pb-2.5 pt-3.5 transition-[box-shadow,border-color] bg-surface shadow-[var(--shadow-lg),var(--inner-highlight)] focus-within:border-divider-strong focus-within:shadow-[var(--shadow-xl),var(--inner-highlight)]"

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

/**
 * Dictation toggle that writes into `value`.
 *
 * - Mic starts recording, the button turns into stop
 * - While recording, a panel above the composer card streams the transcript, settled words normal and tentative ones faint; nothing enters `value` yet
 * - Stop transcribes the last segment and appends the whole transcript to `value`
 * - The panel is positioned against the card, whose class is `relative`
 */
export function ComposerMicButton({ value, onValueChange, disabled }: { value: string; onValueChange: (value: string) => void; disabled?: boolean }) {
  const { isListening, isTranscribing, preview, toggleListening } = useSpeechInput(value, onValueChange)
  return (
    <>
      {(isListening || isTranscribing) && (
        <div role="status" aria-live="polite"
          className="absolute inset-x-0 bottom-full mb-2 flex max-h-40 items-start gap-2 overflow-y-auto rounded-xl border border-divider/50 bg-surface px-3 py-2 text-sm leading-6 text-ink-muted shadow-[var(--shadow-md)]"
        >
          {isTranscribing
            ? <Loader2 className="mt-1 h-3.5 w-3.5 shrink-0 animate-spin text-ink-faint" />
            : <span className="mt-2 h-2 w-2 shrink-0 animate-pulse rounded-full bg-danger" />}
          <span className={cn(!preview.settled && !preview.tentative && "text-ink-faint")}>
            {preview.settled}
            {preview.settled && preview.tentative && " "}
            <span className="text-ink-faint">{preview.tentative}</span>
            {!preview.settled && !preview.tentative && "…"}
          </span>
        </div>
      )}
      <button aria-label={isListening ? "Stop dictation" : isTranscribing ? "Transcribing" : "Start dictation"}
        onClick={() => void toggleListening()}
        disabled={disabled || isTranscribing}
        className={cn(COMPOSER_ICON_BUTTON, isListening && "bg-danger-soft text-danger hover:bg-danger-soft hover:text-danger")}
      >
        {isTranscribing ? <Loader2 className="h-4 w-4 animate-spin" />
          : isListening ? <Square className="h-4 w-4 fill-current" />
          : <Mic className="h-4 w-4" />}
      </button>
    </>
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
