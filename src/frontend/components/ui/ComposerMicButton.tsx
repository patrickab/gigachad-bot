// The composer's dictation button with its live transcript, usable without loading the draft editor.
"use client"

import { Loader2, Mic, Square } from "lucide-react"
import { useSpeechInput } from "@/hooks/useSpeechInput"
import { cn } from "@/lib/utils"

export const COMPOSER_ICON_BUTTON = "rounded-full p-1.5 text-ink-faint transition-colors hover:bg-hover hover:text-ink disabled:opacity-30"

/**
 * Starts and stops a dictation. The transcript streams in a panel above the nearest positioned ancestor and is appended
 * to `value` (or what it answers then) on stop. `disabled` blocks starting only: a running recording can always be stopped.
 */
export function ComposerMicButton({ value, onValueChange, disabled }: { value: string | (() => string); onValueChange: (value: string) => void; disabled?: boolean }) {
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
      <button type="button" aria-label={isListening ? "Stop dictation" : isTranscribing ? "Transcribing" : "Start dictation"}
        onClick={() => void toggleListening()}
        disabled={(disabled && !isListening) || isTranscribing}
        className={cn(COMPOSER_ICON_BUTTON, isListening && "bg-danger-soft text-danger hover:bg-danger-soft hover:text-danger")}
      >
        {isTranscribing ? <Loader2 className="h-4 w-4 animate-spin" />
          : isListening ? <Square className="h-4 w-4 fill-current" />
          : <Mic className="h-4 w-4" />}
      </button>
    </>
  )
}
