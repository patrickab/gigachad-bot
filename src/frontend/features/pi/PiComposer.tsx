// The Pi tab's composer: `ChatInput` wired to a Pi session (prompts, `!` commands, steering and follow-ups, dialogs,
// pasted videos). Its draft and chips live under `piDraftKey(sessionKey)`, which deleting the session forgets.
"use client"

import { useEffect, useEffectEvent, useMemo, useRef, useState, type KeyboardEvent, type ReactNode, type RefObject } from "react"
import { History, Loader2, X } from "lucide-react"
import { openAgentTerminal, type AgentView } from "@/features/editor/ShellTerminal"
import { ChatInput, type ChatInputHandle } from "@/features/chat/composer/ChatInput"
import type { DraftPicker } from "@/features/chat/composer/CompletionMenu"
import { stageChip, useComposerChips } from "@/features/chat/composer/composerChips"
import { piDraftKey } from "@/features/chat/composer/useComposerDraft"
import { ErrorText } from "@/components/ui/ErrorText"
import { useLoaded } from "@/hooks/useLoaded"
import { fetchBytes, fetchPiFiles, keepLocalFile, localFile, pastePiVideo, type PiFileScope } from "@/lib/client"
import type { Attachment } from "@/lib/domain/types"
import { commandNames, composerAction, piCompletions, type ComposerAction } from "./composerInput"
import type { ExtensionDialog, ImageContent, PiCommand } from "./types"

export interface Notice {
  id: string
  text: string
  tone: "info" | "warning" | "error"
  /** A button after the text, e.g. "Open here". */
  action?: { label: string; run: () => void; disabled?: boolean }
}

/** How a message sent while a run streams is queued: delivered after the current tool calls, or once the run ends (F4). */
export type QueueMode = "steer" | "followUp"

/** The composer sends images (Pi image blocks) and videos (a mention), nothing else. */
const acceptsFile = (file: File) => file.type.startsWith("image/") || file.type.startsWith("video/")

/** URL scheme of a stored video attachment, followed by the path it is mentioned as (`@<path>`). It shows from the kept local file. */
const PASTED_VIDEO_SCHEME = "pi-paste:"

const CONFIRM_OPTIONS = ["Yes", "No"]

/** One composer send: what it does, its images, and how it queues while a run streams (Ctrl+Enter steers, Alt+Enter follows up). */
export interface PiSubmit {
  action: ComposerAction
  images: ImageContent[]
  mode: QueueMode
}

/** A `select` or `confirm` dialog as the composer's draft picker, answered with the picked option. */
function dialogPicker(dialog: ExtensionDialog | undefined, answer: PiComposerProps["onAnswerDialog"]): DraftPicker | undefined {
  if (!dialog || (dialog.method !== "select" && dialog.method !== "confirm")) return undefined
  const options = dialog.method === "select" ? dialog.options : CONFIRM_OPTIONS
  return {
    label: dialog.title,
    items: (query) => options
      .filter((option) => option.toLowerCase().includes(query.trim().toLowerCase()))
      .map((option) => ({ key: option, label: option })),
    onPick: (option) => answer(dialog.id, dialog.method === "confirm" ? { confirmed: option === "Yes" } : { value: option }),
    onCancel: () => answer(dialog.id, { cancelled: true }),
  }
}

/** `attachment` (an image) as a Pi image block. */
export async function imageOf(attachment: Attachment): Promise<ImageContent> {
  const blob = localFile(attachment.url) ?? await fetchBytes(attachment.url)
  const reader = new FileReader()
  const { promise, resolve, reject } = Promise.withResolvers<string>()
  reader.onload = () => resolve(String(reader.result))
  reader.onerror = () => reject(reader.error)
  reader.readAsDataURL(blob)
  const dataUrl = await promise
  return { type: "image", data: dataUrl.slice(dataUrl.indexOf(",") + 1), mimeType: attachment.mime }
}

/** The files of `scope` for `@` completion, unranked (the composer ranks them), empty until loaded or when the list fails. */
function useScopeFiles(scope: PiFileScope): string[] {
  return useLoaded(JSON.stringify(scope), loadScopeFiles).value ?? []
}

const loadScopeFiles = (key: string) => fetchPiFiles(JSON.parse(key) as PiFileScope)

/**
 * Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from the next.
 *
 * - `text` with a `label` is staged as a composer chip, without one it is appended to the draft
 * - `files` are attached like pasted files, images go to Pi as image blocks, videos are mentioned like pasted ones
 */
export interface PiInsertion {
  id: number
  text: string
  label?: string
  files?: File[]
}

/** Put `insertion` into the composer of `draftKey` once `enabled`, focus it, then report it through `onInserted`. */
function useInsertion(insertion: PiInsertion | null, enabled: boolean, draftKey: string, onInserted: (() => void) | undefined, inputRef: RefObject<ChatInputHandle | null>) {
  const insertedIdRef = useRef<number | null>(null)
  const reportInserted = useEffectEvent(() => onInserted?.())
  useEffect(() => {
    if (!insertion || !enabled || insertedIdRef.current === insertion.id) return
    insertedIdRef.current = insertion.id
    const input = inputRef.current
    if (insertion.text && insertion.label) stageChip(draftKey, { label: insertion.label, text: insertion.text })
    else if (insertion.text) input?.updateText((draft) => (draft ? `${draft}\n\n${insertion.text}` : insertion.text))
    if (insertion.files?.length) input?.addFiles(insertion.files)
    input?.focus()
    reportInserted()
  }, [insertion, enabled, draftKey, inputRef])
}

interface PiComposerProps {
  sessionKey: string
  /** Whose files `@` completes: a repo under `~/git`, or the session's folder. */
  files: PiFileScope
  running: boolean
  disabled: boolean
  commands: PiCommand[]
  dialog: ExtensionDialog | undefined
  queue: { steering: string[]; followUp: string[] }
  notices: Notice[]
  statusLines: Record<string, string>
  editorText: { text: string } | null
  /** Pinned above the notices, e.g. the subagent roster. */
  roster?: ReactNode
  insertion?: PiInsertion | null
  onInserted?: () => void
  /** Controls of the action row after the "+" menu, e.g. the session's folder. */
  leading?: ReactNode
  /** Readout of the action row before the dictation button, e.g. the session's cost. */
  trailing?: ReactNode
  /** Settles `false` when the send was refused (e.g. its session could not start), the composer then takes the draft back. */
  onSubmit: (submit: PiSubmit) => void | Promise<boolean>
  onAbort: () => Promise<string[]>
  onAnswerDialog: (id: string, answer: { value: string } | { confirmed: boolean } | { cancelled: true }) => void
}

/**
 * gigachad's composer driving Pi: `/` lists Pi's commands, `@` the files of `files`, `!cmd`/`!!cmd` run in the shell, `/compact` compacts.
 *
 * - While a run streams Ctrl+Enter steers, Alt+Enter queues a follow-up, Esc (or Stop) aborts and takes queued messages back into the draft
 * - Composer chips join prompts, a `!` command leaves them staged for the next message
 * - `insertion` goes into the composer once, as soon as it is enabled (`PiInsertion`), `onInserted` follows
 * - `select`/`confirm` dialogs pick in the composer's menu, `input`/`editor` dialogs take the next send as their answer
 * - Queued steering and follow-ups, extension status lines and notices sit above it
 * - A pasted, dropped or attached video is stored in the session folder's `.pi/pastes/`, attached, and mentioned as `@<path>` after the text at send,
 *   the user's Pi extension `~/.pi/agent/extensions/video-paste.ts` (from `~/.os`) turns the mention into frames
 */
// Extension statuses shown inline next to the repo: the agent-proc extension's "<n> running" and "<n> finished",
// each opening the floating terminal on that view of the repo's agent processes
const INLINE_STATUSES: Record<string, { view: AgentView; title: string; icon: ReactNode }> = {
  "agent-proc": { view: "running", title: "Show the running agent processes", icon: <Loader2 className="h-3 w-3 shrink-0 animate-spin text-[var(--md-link)]" /> },
  "agent-proc-finished": { view: "finished", title: "Read the logs of finished agent processes", icon: <History className="h-3 w-3 shrink-0" /> },
}

export function PiComposer({ sessionKey, files: fileScope, running, disabled, commands, dialog, queue, notices, statusLines, editorText, roster, insertion = null, onInserted, leading, trailing, onSubmit, onAbort, onAnswerDialog }: PiComposerProps) {
  const inputRef = useRef<ChatInputHandle>(null)
  const draftKey = piDraftKey(sessionKey)
  const chips = useComposerChips(draftKey)
  const files = useScopeFiles(fileScope)
  const complete = useMemo(() => piCompletions(commands, files), [commands, files])
  const highlightedCommands = useMemo(() => commandNames(commands), [commands])
  const picker = useMemo(() => dialogPicker(dialog, onAnswerDialog), [dialog, onAnswerDialog])
  const textDialog = dialog && (dialog.method === "input" || dialog.method === "editor") ? dialog : undefined
  /** Set while an Alt+Enter keydown passes through `ChatInput`, so its send queues a follow-up. */
  const followUpRef = useRef(false)
  useInsertion(insertion, !disabled, draftKey, onInserted, inputRef)
  const [refusal, setRefusal] = useState<string | null>(null)
  const refuse = (refused: File[]) => setRefusal(`Pi takes images and videos only, not ${refused.map((file) => file.name || "this file").join(", ")}`)
  /** How often each video name was attached: the composer tells its attachments apart by name. */
  const videoNameCounts = useRef(new Map<string, number>())
  const storeVideo = async (video: File): Promise<Attachment> => {
    setRefusal(null)
    const mention = await pastePiVideo(video, fileScope)
    const url = `${PASTED_VIDEO_SCHEME}${mention}`
    keepLocalFile(url, video)
    const name = video.name || "video"
    const count = (videoNameCounts.current.get(name) ?? 0) + 1
    videoNameCounts.current.set(name, count)
    return { name: count === 1 ? name : `${name} (${count})`, mime: video.type, url, active: true }
  }

  useEffect(() => {
    if (editorText) inputRef.current?.updateText(() => editorText.text)
  }, [editorText])

  useEffect(() => {
    if (textDialog?.method === "editor" && textDialog.prefill) inputRef.current?.updateText(() => textDialog.prefill ?? "")
  }, [textDialog])

  const handleSend = async (typed: string, attachments: Attachment[]): Promise<boolean | void> => {
    const mentions = attachments.filter(({ url }) => url.startsWith(PASTED_VIDEO_SCHEME)).map(({ url }) => `@${url.slice(PASTED_VIDEO_SCHEME.length)}`)
    const text = [typed, ...mentions].filter(Boolean).join(" ")
    const mode: QueueMode = followUpRef.current ? "followUp" : "steer"
    if (textDialog) return onAnswerDialog(textDialog.id, { value: text })
    const staged = chips.chips
    const action = composerAction(text, staged.map((chip) => chip.text))
    // `ChatInput` clears the chips right after this send: a command did not use them, so they wait for the next message
    if (action.kind === "bash" && staged.length > 0) queueMicrotask(() => staged.forEach((chip) => stageChip(draftKey, chip)))
    setRefusal(null)
    const images = action.kind === "prompt" ? await Promise.all(attachments.filter((attachment) => attachment.mime.startsWith("image/")).map(imageOf)) : []
    return (await onSubmit({ action, images, mode })) ?? true
  }

  const handleAbort = async () => {
    const restored = await onAbort()
    if (restored.length > 0) inputRef.current?.updateText((current) => [...restored, current].filter(Boolean).join("\n\n"))
  }

  // Before `ChatInput`'s own keys: open menus and dialogs take Escape first through their escape layers, so a free Escape aborts the run
  const handleKeyDownCapture = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.nativeEvent.isComposing) return
    if (event.key === "Enter" && event.altKey && !event.shiftKey) followUpRef.current = true
    if (event.key === "Escape" && running) {
      event.preventDefault()
      event.stopPropagation()
      void handleAbort()
    }
  }

  const queued = [...queue.steering.map((text) => ({ text, kind: "Steer" })), ...queue.followUp.map((text) => ({ text, kind: "Follow-up" }))]
  // Statuses keyed here render beside the workspace label inside the composer, the rest above it
  const inlineStatuses = Object.entries(statusLines).filter(([key]) => key in INLINE_STATUSES)
  const statuses = Object.entries(statusLines).filter(([key]) => !(key in INLINE_STATUSES))

  return (
    <div onKeyDownCapture={handleKeyDownCapture} onKeyDown={() => { followUpRef.current = false }}>
      {roster}
      {/* Floats over the transcript with the composer, so it masks the turns beneath */}
      <div className="pointer-events-auto mx-auto mb-2 flex w-full max-w-2xl flex-col gap-1 rounded-xl bg-paper px-3 py-1.5 text-xs empty:hidden">
        <ErrorText>{refusal}</ErrorText>
        {notices.map((notice) => (
          <p key={notice.id} role="status" className={notice.tone === "error" ? "text-danger" : notice.tone === "warning" ? "text-warning" : "text-ink-muted"}>
            {notice.text}
            {notice.action && (
              <button type="button" disabled={notice.action.disabled} onClick={notice.action.run} className="ml-2 rounded px-0.5 hover:text-ink focus-visible:outline focus-visible:outline-1 disabled:opacity-50">
                {notice.action.label}
              </button>
            )}
          </p>
        ))}
        {queued.map((entry, index) => (
          <p key={`${entry.kind}-${index}`} className="truncate text-ink-muted"><span className="text-ink-faint">{entry.kind}</span> {entry.text}</p>
        ))}
        {statuses.length > 0 && <p className="truncate text-ink-faint">{statuses.map(([key, text]) => <span key={key} className="mr-3">{text}</span>)}</p>}
        {textDialog && (
          <div className="flex items-center gap-2 text-ink-muted">
            <span className="truncate">{textDialog.title}</span>
            <button type="button" aria-label="Cancel" onClick={() => onAnswerDialog(textDialog.id, { cancelled: true })} className="rounded p-0.5 hover:text-ink focus-visible:outline focus-visible:outline-1">
              <X size={12} aria-hidden="true" />
            </button>
          </div>
        )}
      </div>
      <ChatInput
        ref={inputRef}
        chatId={draftKey}
        draftKey={draftKey}
        onSend={handleSend}
        disabled={disabled}
        isStreaming={running}
        sendWhileStreaming
        onCancel={() => void handleAbort()}
        toolsMenu={false}
        placeholder={textDialog && textDialog.method === "input" ? textDialog.placeholder ?? "Message" : "Message"}
        complete={textDialog ? undefined : complete}
        commandNames={highlightedCommands}
        picker={picker}
        storeVideo={storeVideo}
        accept={acceptsFile}
        onRefused={refuse}
        leading={inlineStatuses.length > 0
          ? <span className="flex min-w-0 items-center">{leading}{inlineStatuses.map(([key, text]) => <button key={key} type="button" onClick={() => openAgentTerminal(INLINE_STATUSES[key].view)} title={INLINE_STATUSES[key].title} className="flex min-w-0 items-center gap-1 rounded px-1 text-xs text-ink-faint hover:bg-hover hover:text-ink transition-colors">{INLINE_STATUSES[key].icon}<span className="truncate">{text}</span></button>)}</span>
          : leading}
        trailing={trailing}
      />
    </div>
  )
}
