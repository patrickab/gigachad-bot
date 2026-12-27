// The Pi tab's composer: `ChatInput` wired to a Pi session (prompts, `!` commands, steering and follow-ups, dialogs,
// pasted videos). Its draft and chips live under `piDraftKey(sessionKey)`, which deleting the session forgets.
// - Images are never dropped: a send that cannot carry them (`!`, `/compact`, a dialog's answer) is refused with a notice
// - `ChatInput` counts a `!` command as sent whatever its outcome, else its restore would stage the unused chips a second time
// - A prompt sent while no turn runs starts the performance record `send` here, before its images are read; what takes it up ends
//   the record (`ThreadView`)
// - A message that left another composer and failed comes back as an insertion (`returnedMessage`)
"use client"

import { useEffect, useEffectEvent, useMemo, useRef, useState, type KeyboardEvent, type ReactNode, type RefObject } from "react"
import { Loader2, X } from "lucide-react"
import { openAgentTerminal } from "@/features/editor/ShellTerminal"
import { ChatInput, type ChatInputHandle } from "@/features/conversation/composer/ChatInput"
import { itemOf, threadItem, useTabValue } from "@/contexts/TabContext"
import type { DraftPicker } from "@/features/conversation/composer/CompletionMenu"
import { commentsFor, restoreComments } from "@/components/content/passages/commentStore"
import { commentsMessage, type PassageComment } from "@/components/content/passages/passage"
import { stageChip, useComposerChips, type ComposerChip } from "@/features/conversation/composer/composerChips"
import { useComposerDraft } from "@/features/conversation/composer/useComposerDraft"
import { piDraftKey } from "./composerInput"
import { inboxOrder } from "./SessionInbox"
import { ErrorText } from "@/components/ui/ErrorText"
import { useLoaded } from "@/hooks/useLoaded"
import { fetchBytes, fetchPiFiles, keepLocalFile, localFile, pastePiVideo, type PiFileScope, type TakenBackMessage } from "@/lib/client"
import type { Attachment } from "@/lib/domain/types"
import { cancelInteraction, startInteraction } from "@/lib/perf"
import { describeError } from "@/lib/utils"
import { composerAction, draftOf, type ComposerAction } from "./composerInput"
import { useSkillCommands } from "./useSkillCommands"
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

/** An image block with the attachment it was read from, which shows it as a composer chip again when its message fails. */
export interface AttachedImage extends ImageContent {
  attachment: Attachment
}

/** One composer send: what it does, its images, and how it queues while a run streams (Ctrl+Enter steers, Alt+Enter follows up). */
export interface PiSubmit {
  action: ComposerAction
  images: AttachedImage[]
  mode: QueueMode
  /** The prompt's text without the waiting comments, set while some wait: what a command or `/btw` runs with. */
  textWithoutComments?: string
}

/** Whether a submit went out; `withoutComments`: it did as `textWithoutComments`, so the comments keep waiting. */
export type PiSubmitResult = boolean | "withoutComments"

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

export function imagesAmong(attachments: Attachment[]): Attachment[] {
  return attachments.filter(({ mime }) => mime.startsWith("image/"))
}

/** Why a send with images was refused; `what` names the command that has no place for them. */
export function imageRefusal(what: string): string {
  return `${what} takes no images`
}

/** `attachment` (an image) as a Pi image block. */
export async function imageOf(attachment: Attachment): Promise<AttachedImage> {
  const blob = localFile(attachment.url) ?? await fetchBytes(attachment.url)
  const reader = new FileReader()
  const { promise, resolve, reject } = Promise.withResolvers<string>()
  reader.onload = () => resolve(String(reader.result))
  reader.onerror = () => reject(reader.error)
  reader.readAsDataURL(blob)
  const dataUrl = await promise
  return { type: "image", data: dataUrl.slice(dataUrl.indexOf(",") + 1), mimeType: attachment.mime, attachment }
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
 * - `attachments` are stored already and become chips as they are
 */
export interface PiInsertion {
  id: number
  text: string
  label?: string
  files?: File[]
  attachments?: Attachment[]
}

/** The text a user types for `action`. */
function typedText(action: ComposerAction): string {
  if (action.kind === "bash") return `${action.excludeFromContext ? "!!" : "!"}${action.command}`
  if (action.kind === "compact") return ["/compact", action.instructions].filter(Boolean).join(" ")
  return action.text
}

/** A message that could not be sent, as the insertion that puts it back into a composer: its text and its images as chips. */
export function returnedMessage(action: ComposerAction, attachments: Attachment[]): PiInsertion {
  return { id: Date.now(), text: typedText(action), attachments }
}

/** A waiting message taken off the queue to be changed, as the insertion that puts it into the composer; `text` as the user typed it. */
export function takenBackMessage(text: string, images: TakenBackMessage["images"]): PiInsertion {
  const files = images.map(({ mimeType, data }, index) => {
    const bytes = Uint8Array.from(atob(data), (char) => char.charCodeAt(0))
    return new File([bytes], `image-${index + 1}.${mimeType.split("/")[1] ?? "png"}`, { type: mimeType })
  })
  return { id: Date.now(), text, files }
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
    insertion.attachments?.forEach((attachment) => input?.addAttachment(attachment))
    input?.focus()
    reportInserted()
  }, [insertion, enabled, draftKey, inputRef])
}

interface PiComposerProps {
  /** The composer's input, for an owner that reads its draft. */
  inputRef?: RefObject<ChatInputHandle | null>
  /** The thread's id, or a launcher's `new:<repo>`. */
  sessionKey: string
  /** Whose files `@` completes: a repo under `~/git`, or the session's folder. */
  files: PiFileScope
  running: boolean
  disabled: boolean
  commands: PiCommand[]
  /** Whether `commands` are still on their way: the `/` menu says so. */
  areCommandsLoading?: boolean
  /** Each edit the user types, for an owner that loads `commands` only then. */
  onType?: () => void
  dialog: ExtensionDialog | undefined
  /** The messages the agent has not read yet, nearest above the draft. */
  pending?: ReactNode
  notices: Notice[]
  statusLines: Record<string, string>
  editorText: { text: string } | null
  /** The cards of the open secret requests, pinned above the notices. */
  secretRequests?: ReactNode
  insertion?: PiInsertion | null
  onInserted?: () => void
  /** Controls of the action row after the "+" menu, e.g. the session's folder. */
  leading?: ReactNode
  /** Readout of the action row before the dictation button, e.g. the session's cost. */
  trailing?: ReactNode
  /** Settles `false` when the send was refused (e.g. its session could not start), the composer then takes the draft back. */
  onSubmit: (submit: PiSubmit) => void | Promise<PiSubmitResult>
  onAbort: () => Promise<string[]>
  onAnswerDialog: (id: string, answer: { value: string } | { confirmed: boolean } | { cancelled: true }) => void
}

/**
 * gigachad's composer driving Pi: `/` lists Pi's commands and the user's skill library (expanded by the backend at send), `@` the files of `files`, `!cmd`/`!!cmd` run in the shell, `/compact` compacts.
 *
 * - While a run streams Ctrl+Enter steers, Alt+Enter queues a follow-up, Esc (or Stop) aborts and takes queued messages back into the draft
 * - On an empty composer Ctrl+Enter opens the next session of the inbox in this tab, Alt+Enter the previous one
 * - Composer chips join prompts, a `!` command leaves them staged for the next message
 * - `insertion` goes into the composer once, as soon as it is enabled (`PiInsertion`), `onInserted` follows
 * - `select`/`confirm` dialogs pick in the composer's menu, `input`/`editor` dialogs take the next send as their answer
 * - Queued steering and follow-ups, extension status lines and notices sit above it
 * - A pasted, dropped or attached video is stored in the session folder's `.pi/pastes/`, attached, and mentioned as `@<path>` after the text at send,
 *   the user's Pi extension `~/.pi/agent/extensions/video-paste.ts` (from `~/.os`) turns the mention into frames
 */
// The `terminal` tool's status line, "<n> running": shown inline next to the repo, it opens the floating terminal on the thread's processes
const RUNNING_PROCESSES_STATUS = "agent-proc"

export function PiComposer({ inputRef: ownerInputRef, sessionKey, files: fileScope, running, disabled, commands, areCommandsLoading = false, onType, dialog, pending, notices, statusLines, editorText, secretRequests, insertion = null, onInserted, leading, trailing, onSubmit, onAbort, onAnswerDialog }: PiComposerProps) {
  const ownInputRef = useRef<ChatInputHandle>(null)
  const inputRef = ownerInputRef ?? ownInputRef
  const draftKey = piDraftKey(sessionKey)
  // A launcher's key holds its repo's path, and the backend refuses slashes in an upload's conversation
  const uploadFolder = draftKey.replaceAll("/", "-")
  const chips = useComposerChips(draftKey)
  const [draft, setDraft] = useComposerDraft(draftKey)
  const files = useScopeFiles(fileScope)
  const { complete, commandNames, completionNote } = useSkillCommands(commands, files, areCommandsLoading)
  const picker = useMemo(() => dialogPicker(dialog, onAnswerDialog), [dialog, onAnswerDialog])
  const textDialog = dialog && (dialog.method === "input" || dialog.method === "editor") ? dialog : undefined
  /** Set while an Alt+Enter keydown passes through `ChatInput`, so its send queues a follow-up. */
  const followUpRef = useRef(false)
  const tabValue = useTabValue()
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
  }, [editorText, inputRef])

  useEffect(() => {
    if (textDialog?.method === "editor" && textDialog.prefill) inputRef.current?.updateText(() => textDialog.prefill ?? "")
  }, [textDialog, inputRef])

  /** Send a `!` command: the `staged` chips and `comments` stay for the next message, `draft` and `attachments` come back when it fails. */
  const sendShellCommand = async (submit: PiSubmit, staged: readonly ComposerChip[], comments: readonly PassageComment[], draft: string, attachments: Attachment[]) => {
    // `ChatInput` clears its chips, comments and draft right after this send
    await Promise.resolve()
    staged.forEach((chip) => stageChip(draftKey, chip))
    restoreComments(draftKey, comments)
    const isSent = await Promise.resolve(onSubmit(submit)).catch(() => false)
    if (isSent !== false) return
    setDraft((current) => (current ? `${draft}\n\n${current}` : draft))
    attachments.forEach((attachment) => inputRef.current?.addAttachment(attachment))
  }

  const handleSend = async (typed: string, attachments: Attachment[]): Promise<boolean | void> => {
    const mentions = attachments.filter(({ url }) => url.startsWith(PASTED_VIDEO_SCHEME)).map(({ url }) => `@${url.slice(PASTED_VIDEO_SCHEME.length)}`)
    const text = [typed, ...mentions].filter(Boolean).join(" ")
    const comments = commentsFor(draftKey)
    const commentsText = commentsMessage(comments)
    // An answer to a dialog and `/compact` are no message to the agent: the comments, which `ChatInput` clears, keep waiting
    const withoutComments = [draftOf(typed, [commentsText]), ...mentions].filter(Boolean).join(" ")
    const keepComments = async (result: ReturnType<typeof onSubmit>) => {
      const isSent = (await result) !== false
      if (isSent) restoreComments(draftKey, comments)
      return isSent
    }
    const mode: QueueMode = followUpRef.current ? "followUp" : "steer"
    const imageAttachments = imagesAmong(attachments)
    const refuseImages = (what: string) => {
      setRefusal(imageRefusal(what))
      return false
    }
    if (textDialog) {
      if (imageAttachments.length > 0) return refuseImages("An answer")
      // Enter meant for the waiting comments must not answer the question with nothing
      if (!withoutComments.trim()) return false
      return keepComments(onAnswerDialog(textDialog.id, { value: withoutComments }))
    }
    const staged = chips.chips
    const chipTexts = [...staged.map((chip) => chip.text), commentsText]
    // Mentions follow the staged texts: a shell command is told by the typed words, so no staged text ever reaches the shell
    const typedAction = composerAction([draftOf(typed, chipTexts), ...mentions].filter(Boolean).join(" "), [])
    const action = typedAction.kind === "bash" ? typedAction : composerAction(text, chipTexts)
    if (action.kind !== "prompt" && imageAttachments.length > 0) return refuseImages(action.kind === "compact" ? "/compact" : "A shell command")
    setRefusal(null)
    if (action.kind === "bash") {
      void sendShellCommand({ action, images: [], mode }, staged, comments, draftOf(typed, chipTexts), attachments)
      return true
    }
    if (action.kind === "compact") return keepComments(onSubmit({ action: composerAction(withoutComments, []), images: [], mode }))
    // Into a running turn it is no `send`: its first output waits for the step the model is in
    const isSend = !running
    if (isSend) startInteraction("send")
    let images: AttachedImage[]
    try {
      images = await Promise.all(imageAttachments.map(imageOf))
    } catch (reason) {
      if (isSend) cancelInteraction("send")
      setRefusal(`Could not read an attached image: ${describeError(reason)}`)
      return false
    }
    const result = await onSubmit({ action, images, mode, ...(comments.length > 0 && { textWithoutComments: withoutComments }) })
    if (result !== "withoutComments") return result ?? true
    restoreComments(draftKey, comments)
    return true
  }

  const handleAbort = async () => {
    const restored = await onAbort()
    if (restored.length > 0) inputRef.current?.updateText((current) => [...restored, current].filter(Boolean).join("\n\n"))
  }

  /** What the tab shows when that is an agent session; null for the chat docked at a document, whose tab must stay. */
  const piItem = tabValue && itemOf(tabValue.tab, "pi")
  /** Leaving the session would lose a running upload. */
  const isUploading = () => inputRef.current?.isUploading() ?? false
  const isComposerEmpty = () => !draft.trim() && !isUploading() && chips.chips.length === 0 && (inputRef.current?.attachments().length ?? 0) === 0 && commentsFor(draftKey).length === 0

  /** Opens the inbox's next (`step` 1) or previous (-1) session in this tab; from a session the inbox does not list, the first or the last. */
  const openNeighbour = async (step: 1 | -1) => {
    const inbox = await inboxOrder()
    const index = inbox.findIndex((row) => row.key === piItem?.pi?.threadId)
    const target = index < 0 ? (step > 0 ? inbox[0] : inbox.at(-1)) : inbox[index + step]
    if (target && !isUploading()) tabValue?.setWorkspaceItem(threadItem(target.thread, null))
  }

  // Before `ChatInput`'s own keys: open menus and dialogs take Escape first through their escape layers, so a free Escape aborts the run
  const handleKeyDownCapture = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.nativeEvent.isComposing) return
    // React also passes on the keys of a dialog opened from the composer row, which lies elsewhere in the page
    if (!event.currentTarget.contains(event.target as Node)) return
    // On an empty composer Ctrl+Enter steps to the next session of the inbox, Alt+Enter to the previous one
    // An open dialog of the agent takes every Enter
    if (event.key === "Enter" && (event.ctrlKey || event.altKey) && !event.metaKey && !event.shiftKey && piItem && !dialog && isComposerEmpty()) {
      event.preventDefault()
      event.stopPropagation()
      // Held on after a send, the key must not leave the session just messaged
      if (!event.repeat) void openNeighbour(event.altKey ? -1 : 1)
      return
    }
    if (event.key === "Enter" && event.altKey && !event.shiftKey) followUpRef.current = true
    if (event.key === "Escape" && running) {
      event.preventDefault()
      event.stopPropagation()
      void handleAbort()
    }
  }

  // The running processes render beside the workspace label inside the composer, the other statuses above it
  const { [RUNNING_PROCESSES_STATUS]: runningProcesses, ...otherStatusLines } = statusLines
  const statuses = Object.entries(otherStatusLines)

  return (
    <div onKeyDownCapture={handleKeyDownCapture} onKeyDown={() => { followUpRef.current = false }}>
      {secretRequests}
      {/* Floats over the transcript with the composer, so it masks the turns beneath */}
      <div className="pointer-events-auto mx-auto mb-2 flex w-full max-w-2xl flex-col gap-1 rounded-xl bg-paper px-3 py-1.5 text-xs empty:hidden">
        <ErrorText>{refusal}</ErrorText>
        {notices.map((notice) => (
          <p key={notice.id} role="status" className={notice.tone === "error" ? "text-danger" : notice.tone === "warning" ? "text-warning" : "text-ink-muted"}>
            {notice.text}
            {notice.action && (
              <button type="button" disabled={notice.action.disabled} onClick={notice.action.run} className="ml-2 rounded px-0.5 hover:text-ink disabled:opacity-50">
                {notice.action.label}
              </button>
            )}
          </p>
        ))}
        {pending}
        {statuses.length > 0 && <p className="truncate text-ink-faint">{statuses.map(([key, text]) => <span key={key} className="mr-3">{text}</span>)}</p>}
        {textDialog && (
          <div className="flex items-center gap-2 text-ink-muted">
            <span className="truncate">{textDialog.title}</span>
            <button type="button" aria-label="Cancel" onClick={() => onAnswerDialog(textDialog.id, { cancelled: true })} className="rounded p-0.5 hover:text-ink">
              <X size={12} aria-hidden="true" />
            </button>
          </div>
        )}
      </div>
      <ChatInput
        ref={inputRef}
        chatId={uploadFolder}
        draftKey={draftKey}
        onSend={handleSend}
        disabled={disabled}
        isStreaming={running}
        sendWhileStreaming
        onCancel={() => void handleAbort()}
        placeholder={textDialog?.method === "input" ? textDialog.placeholder : undefined}
        complete={textDialog ? undefined : complete}
        completionNote={completionNote}
        onType={onType}
        commandNames={commandNames}
        picker={picker}
        storeVideo={storeVideo}
        accept={acceptsFile}
        onRefused={refuse}
        leading={runningProcesses
          ? <span className="flex min-w-0 items-center">{leading}<button type="button" onClick={() => openAgentTerminal(sessionKey)} title="Show the running agent processes" className="flex min-w-0 items-center gap-1 rounded px-1 text-xs text-ink-faint hover:bg-hover hover:text-ink transition-colors"><Loader2 className="h-3 w-3 shrink-0 animate-spin text-[var(--md-link)]" /><span className="truncate">{runningProcesses}</span></button></span>
          : leading}
        trailing={trailing}
      />
    </div>
  )
}
