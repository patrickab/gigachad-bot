// The phone composer (contract mobile-ui): one card with a growing text field over its controls: attach, the caller's pickers,
// dictation, Stop while a run streams, and Send. Where the session allows sending into a run, the user picks steer (into
// the running turn) or follow-up (after it).
// - Send is a button, never Enter: the phone keyboard's Enter writes a new line
// - The draft lives in `drafts.ts`, which also carries the send: the field empties at once and stays editable, and a rejection
//   of `onSend` puts the message back in front of what was typed since, with the reason
// - What `onInterrupt` hands back (held follow-ups) goes in front of the draft
// - A send into an idle conversation is recorded as `send` where `sendRecord` is given; the view that paints it marks its steps
// - Dictation shows only where the browser gives a page the microphone (a secure address)
"use client"

import { useCallback, useRef, useState, type FormEvent, type ReactNode, type SetStateAction } from "react"
import { ArrowUp, FileText, Loader2, Plus, Square, X } from "lucide-react"
import { ComposerMicButton } from "@/components/ui/ComposerMicButton"
import { ErrorText } from "@/components/ui/ErrorText"
import { cancelInteraction, startInteraction } from "@/lib/perf"
import { cn, describeError } from "@/lib/utils"
import { isImageFile } from "./composerFiles"
import { addToDraft, readDraft, submitDraft, updateDraft, useDraft, type DraftMessage } from "./drafts"

/** `prompt` while idle; while running the user's pick: `steer` into the turn or `followUp` after it. */
export type ComposerSendMode = "prompt" | "steer" | "followUp"
type QueueMode = Exclude<ComposerSendMode, "prompt">

const QUEUE_MODES: { mode: QueueMode; label: string }[] = [
  { mode: "steer", label: "Steer" },
  { mode: "followUp", label: "Follow up" },
]

export interface MobileComposerProps {
  isRunning: boolean
  /** Nothing can be sent or stopped yet, e.g. before the session is read. */
  disabled?: boolean
  /** Rejects to put the message back into the draft; the rejection's message is shown. */
  onSend: (text: string, mode: ComposerSendMode, files: readonly File[]) => Promise<void>
  /** Stops the run; resolves what to put back into the draft. Absent: the composer has nothing to stop. */
  onInterrupt?: () => Promise<DraftMessage>
  /** While running, offer steer or follow-up; absent, sending waits until the run ends. */
  canSendWhileRunning?: boolean
  /** Shown above the field, e.g. the messages waiting; it may add to the draft. */
  above?: (addToDraft: (added: DraftMessage) => void) => ReactNode
  /** Why the oldest queued message did not go out, with a button that takes them all back into the draft. */
  waiting?: string | null
  /** While a queued message is being sent, none can be taken back. */
  isSendingQueued?: boolean
  /** Controls of the action row, e.g. a model picker. */
  controls?: ReactNode
  /** The file types to attach, as an input's `accept`; absent, the composer takes no files. */
  accept?: string
  /** Names the conversation's draft in `drafts.ts`. */
  draftKey: string
  /** Records a send as `send`; `key` names the conversation that will paint it. Absent where no view paints one. */
  sendRecord?: { key?: string }
  placeholder?: string
  /** The field's height in lines while it is empty. */
  minRows?: number
}

function FileTile({ file, onRemove }: { file: File; onRemove: () => void }) {
  // The image's link lives exactly as long as its element
  const showImage = useCallback((image: HTMLImageElement) => {
    const url = URL.createObjectURL(file)
    image.src = url
    return () => URL.revokeObjectURL(url)
  }, [file])
  return (
    <li className="relative shrink-0">
      {isImageFile(file)
        // eslint-disable-next-line @next/next/no-img-element -- a local object URL
        ? <img ref={showImage} alt={file.name} className="h-16 w-16 rounded-xl border border-divider object-cover" />
        : <span className="flex h-16 max-w-44 items-center gap-2 rounded-xl border border-divider px-3 text-xs text-ink-muted"><FileText className="h-4 w-4 shrink-0" aria-hidden="true" /><span className="truncate">{file.name}</span></span>}
      <button type="button" aria-label={`Remove ${file.name}`} onClick={onRemove} className="absolute -right-3 -top-3 flex h-11 w-11 items-center justify-center">
        <span className="flex h-5 w-5 items-center justify-center rounded-full bg-ink text-paper"><X className="h-3 w-3" aria-hidden="true" /></span>
      </button>
    </li>
  )
}

export function MobileComposer({
  isRunning, disabled = false, onSend, onInterrupt, canSendWhileRunning = false, above, waiting = null, isSendingQueued = false, controls,
  accept, draftKey, sendRecord, placeholder = "Message", minRows = 1,
}: MobileComposerProps) {
  const { text, files, outgoing, error } = useDraft(draftKey)
  const [queueMode, setQueueMode] = useState<QueueMode>("steer")
  const [interruptError, setInterruptError] = useState<string | null>(null)
  const pickerRef = useRef<HTMLInputElement>(null)
  const isSendBlockedByRun = isRunning && !canSendWhileRunning
  const canSend = !disabled && !outgoing && !isSendBlockedByRun && (text.trim().length > 0 || files.length > 0)
  const canDictate = typeof navigator !== "undefined" && navigator.mediaDevices !== undefined

  const setText = (next: SetStateAction<string>) => updateDraft(draftKey, { text: typeof next === "function" ? next(readDraft(draftKey).text) : next })
  const setFiles = (next: readonly File[]) => updateDraft(draftKey, { files: next })

  const send = (event: FormEvent) => {
    event.preventDefault()
    if (!canSend) return
    setInterruptError(null)
    if (sendRecord && !isRunning) startInteraction("send", sendRecord)
    void submitDraft(draftKey, (message) => onSend(message.text, isRunning ? queueMode : "prompt", message.files))
  }

  const interrupt = async () => {
    if (!onInterrupt) return
    setInterruptError(null)
    cancelInteraction("send")
    try {
      addToDraft(draftKey, await onInterrupt(), "front")
    } catch (reason) {
      setInterruptError(describeError(reason))
    }
  }

  return (
    <form onSubmit={send} className="flex shrink-0 flex-col gap-1.5 px-2 pt-1 pb-[max(0.5rem,env(safe-area-inset-bottom))]">
      {above?.((added) => addToDraft(draftKey, added, "end"))}
      {waiting && (
        <p role="status" className="flex items-center justify-between gap-2 px-2 text-xs text-ink-muted">
          {waiting}
          <button type="button" className="min-h-11 shrink-0 underline disabled:opacity-50" disabled={isSendingQueued} onClick={() => void interrupt()}>Take back</button>
        </p>
      )}
      <ErrorText className="px-2">{interruptError ?? error}</ErrorText>
      <div className="relative flex flex-col rounded-3xl border border-divider bg-surface shadow-[var(--shadow-composer)] focus-within:border-divider-strong">
        {isRunning && canSendWhileRunning && (
          <div role="radiogroup" aria-label="While running" className="flex gap-1 px-2 pt-1">
            {QUEUE_MODES.map(({ mode, label }) => (
              <button key={mode} type="button" role="radio" aria-checked={queueMode === mode} onClick={() => setQueueMode(mode)} className="flex min-h-11 items-center">
                <span className={cn("rounded-full px-3 py-1 text-xs", queueMode === mode ? "bg-surface-elevated font-medium text-ink" : "text-ink-subtle")}>{label}</span>
              </button>
            ))}
          </div>
        )}
        {files.length > 0 && (
          <ul aria-label="Attached files" className="flex gap-3 overflow-x-auto px-3 pb-1 pt-3">
            {files.map((file, index) => <FileTile key={index} file={file} onRemove={() => setFiles(files.filter((held) => held !== file))} />)}
          </ul>
        )}
        <textarea
          aria-label="Message"
          rows={minRows}
          value={text}
          placeholder={outgoing ? "Sending…" : placeholder}
          disabled={disabled}
          onChange={(event) => setText(event.target.value)}
          className="field-sizing-content max-h-[35dvh] w-full resize-none bg-transparent px-4 pb-1 pt-3 text-base text-ink outline-none placeholder:text-ink-faint"
        />
        <div className="flex items-center gap-0.5 px-1.5 pb-1.5">
          {accept !== undefined && (
            <>
              <input ref={pickerRef} type="file" accept={accept} multiple hidden aria-label="Files to attach"
                onChange={(event) => {
                  // Copied first: clearing the input empties its list
                  const picked = [...(event.target.files ?? [])]
                  event.target.value = ""
                  setFiles([...readDraft(draftKey).files, ...picked])
                }} />
              <button type="button" aria-label="Attach" disabled={disabled} onClick={() => pickerRef.current?.click()}
                className="flex h-11 w-11 shrink-0 items-center justify-center rounded-full text-ink-subtle active:bg-hover disabled:opacity-40">
                <Plus className="h-5 w-5" aria-hidden="true" />
              </button>
            </>
          )}
          <div className="flex min-w-0 flex-1 items-center gap-1">{controls}</div>
          {canDictate && <span className="[&>button]:flex [&>button]:h-11 [&>button]:w-11 [&>button]:items-center [&>button]:justify-center"><ComposerMicButton value={text} onValueChange={setText} disabled={disabled} /></span>}
          {isRunning && onInterrupt && (
            <button type="button" aria-label="Stop" disabled={disabled} onClick={() => void interrupt()}
              className="flex h-11 w-11 shrink-0 items-center justify-center">
              <span className="flex h-9 w-9 items-center justify-center rounded-full border border-divider-strong text-ink active:bg-hover"><Square className="h-3.5 w-3.5 fill-current" aria-hidden="true" /></span>
            </button>
          )}
          <button type="submit" aria-label="Send" disabled={!canSend} className="flex h-11 w-11 shrink-0 items-center justify-center disabled:opacity-40">
            <span className="flex h-9 w-9 items-center justify-center accent-send rounded-full bg-ink text-paper active:opacity-80">
              {outgoing ? <Loader2 className="h-5 w-5 animate-spin" aria-hidden="true" /> : <ArrowUp className="h-5 w-5" aria-hidden="true" />}
            </span>
          </button>
        </div>
      </div>
    </form>
  )
}
