// The composer of a coding agent's session: prompts, shell commands, steering and follow-ups, answers to dialogs, images and videos.
"use client"

import { useEffect, useEffectEvent, useMemo, useRef, useState, type KeyboardEvent, type ReactNode, type RefObject } from "react"
import { Loader2, X } from "lucide-react"
import { openAgentTerminal } from "@/features/editor/ShellTerminal"
import { ChatInput, type ChatInputHandle, type ComposerMessage, type SendAnswer, type SendOutcome } from "@/features/conversation/composer/ChatInput"
import { itemOf, threadItem, useSteadyTab } from "@/contexts/TabContext"
import type { DraftPicker } from "@/features/conversation/composer/CompletionMenu"
import { stageChip, stagedChips } from "@/features/conversation/composer/composerChips"
import { composerDraftText } from "@/features/conversation/composer/useComposerDraft"
import { inboxOrder } from "./SessionInbox"
import { ErrorText } from "@/components/ui/ErrorText"
import { isInWindow } from "@/components/ui/snap-view/ModeKeys"
import { isModeOpen } from "@/components/ui/snap-view/sidebarTools"
import { useLoaded } from "@/hooks/useLoaded"
import { fetchBytes, fetchPiFiles, keepLocalFile, localFile, pastePiVideo, type PiFileScope, type SessionRow, type TakenBackMessage } from "@/lib/client"
import type { Attachment } from "@/lib/domain/types"
import { cancelInteraction, startInteraction } from "@/lib/perf"
import { blobToDataUrl, describeError, filesOfBase64Images } from "@/lib/utils"
import { composerAction, piDraftKey, type ComposerAction } from "./composerInput"
import { useSkillCommands } from "./useSkillCommands"
import type { ExtensionDialog, ImageContent, PiCommand } from "./types"

export interface Notice {
  id: string
  text: string
  tone: "info" | "warning" | "error"
  /** A button after the text, e.g. "Open here". */
  action?: { label: string; run: () => void; disabled?: boolean }
}

/** How a message sent while a run streams is queued: delivered after the current tool calls, or once the run ends. */
export type QueueMode = "steer" | "followUp"

const acceptsFile = (file: File) => file.type.startsWith("image/") || file.type.startsWith("video/")

/** URL scheme of a stored video attachment, followed by the path it is mentioned as (`@<path>`). It shows from the kept local file. */
const PASTED_VIDEO_SCHEME = "pi-paste:"

const CONFIRM_OPTIONS = ["Yes", "No"]

/** Key of the status line "<n> running" of the agent's own processes. */
const RUNNING_PROCESSES_STATUS = "agent-proc"

const REFUSED: SendAnswer = { outcome: "refused" }

/** An image block with the attachment it was read from. */
export interface AttachedImage extends ImageContent {
  attachment: Attachment
}

export interface PiSubmit {
  action: ComposerAction
  images: AttachedImage[]
  mode: QueueMode
  /** The prompt's text without the waiting comments, set while some wait: what a command or `/btw` runs with. */
  textWithoutComments?: string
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

export function imagesAmong(attachments: Attachment[]): Attachment[] {
  return attachments.filter(({ mime }) => mime.startsWith("image/"))
}

/** Why a send with images was refused; `what` names the command that has no place for them. */
export function imageRefusal(what: string): string {
  return `${what} takes no images`
}

export async function imageOf(attachment: Attachment): Promise<AttachedImage> {
  const blob = localFile(attachment.url) ?? await fetchBytes(attachment.url)
  const dataUrl = await blobToDataUrl(blob)
  return { type: "image", data: dataUrl.slice(dataUrl.indexOf(",") + 1), mimeType: attachment.mime, attachment }
}

/** The files of `scope`, empty until loaded or when that fails. */
function useScopeFiles(scope: PiFileScope): string[] {
  return useLoaded(JSON.stringify(scope), loadScopeFiles).value ?? []
}

const loadScopeFiles = (key: string) => fetchPiFiles(JSON.parse(key) as PiFileScope)

/** Text or files put into the composer from outside, e.g. a quoted selection. */
export interface PiInsertion {
  /** Tells one request from the next. */
  id: number
  /** Appended to the draft, with a `label` staged as a chip instead. */
  text: string
  label?: string
  /** Attached like pasted files. */
  files?: File[]
  /** Files stored already. */
  attachments?: Attachment[]
}

/** The text a user types for `action`. */
function typedText(action: ComposerAction): string {
  if (action.kind === "bash") return `${action.excludeFromContext ? "!!" : "!"}${action.command}`
  if (action.kind === "compact") return ["/compact", action.instructions].filter(Boolean).join(" ")
  return action.text
}

/** The insertion that puts a message that could not be sent back into a composer. */
export function returnedMessage(action: ComposerAction, attachments: Attachment[]): PiInsertion {
  return { id: Date.now(), text: typedText(action), attachments }
}

/** The insertion that puts a message taken off the queue back into the composer. */
export function takenBackMessage(text: string, images: TakenBackMessage["images"]): PiInsertion {
  return { id: Date.now(), text, files: filesOfBase64Images(images) }
}

/** Put `insertion` into the composer of `draftKey` once it is `enabled`, one time per insertion id. */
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
  inputRef?: RefObject<ChatInputHandle | null>
  /** The thread's id, or a launcher's `new:<repo>`. */
  sessionKey: string
  /** Whose files `@` completes. */
  files: PiFileScope
  running: boolean
  disabled: boolean
  commands: PiCommand[]
  areCommandsLoading?: boolean
  /** Each edit the user types, for an owner that loads `commands` only then. */
  onType?: () => void
  dialog: ExtensionDialog | undefined
  /** The messages the agent has not read yet, nearest above the draft. */
  pending?: ReactNode
  notices: Notice[]
  statusLines: Record<string, string>
  /** The cards of the open secret requests, pinned above the notices. */
  secretRequests?: ReactNode
  insertion?: PiInsertion | null
  onInserted?: () => void
  /** Controls of the action row after the "+" menu, e.g. the session's folder. */
  leading?: ReactNode
  /** Readout of the action row before the dictation button, e.g. the session's cost. */
  trailing?: ReactNode
  /** No answer means it was sent. */
  onSubmit: (submit: PiSubmit) => void | Promise<SendOutcome>
  /** Runs on Enter while there is nothing to send. */
  onEmptyEnter?: () => void
  /** Resolves to the messages taken off the queue, which go back into the draft. */
  onAbort: () => Promise<string[]>
  onAnswerDialog: (id: string, answer: { value: string } | { confirmed: boolean } | { cancelled: true }) => void
}

/**
 * Sends prompts, `!cmd`/`!!cmd` shell commands and `/compact` to a session.
 *
 * - While a run streams Enter steers, Alt+Enter queues a follow-up, Esc aborts and takes queued messages back into the draft
 * - Ctrl+Enter sends a prompt and opens the inbox's next session in this tab once it is sent
 * - On an empty composer Ctrl+Enter only opens the next session, Alt+Enter the previous one
 * - `select` and `confirm` dialogs pick in the composer's menu, `input` and `editor` dialogs take the next send as their answer
 * - A send that has no place for its images is refused with a notice
 */
export function PiComposer({ inputRef: ownerInputRef, sessionKey, files: fileScope, running, disabled, commands, areCommandsLoading = false, onType, dialog, pending, notices, statusLines, secretRequests, insertion = null, onInserted, leading, trailing, onSubmit, onEmptyEnter, onAbort, onAnswerDialog }: PiComposerProps) {
  const ownInputRef = useRef<ChatInputHandle>(null)
  const inputRef = ownerInputRef ?? ownInputRef
  const draftKey = piDraftKey(sessionKey)
  // A launcher's key holds its repo's path, and the backend refuses slashes in an upload's conversation
  const uploadFolder = draftKey.replaceAll("/", "-")
  const files = useScopeFiles(fileScope)
  const { complete, commandNames, completionNote } = useSkillCommands(commands, files, areCommandsLoading)
  const picker = useMemo(() => dialogPicker(dialog, onAnswerDialog), [dialog, onAnswerDialog])
  const textDialog = dialog && (dialog.method === "input" || dialog.method === "editor") ? dialog : undefined
  const enclosingTab = useSteadyTab()
  useInsertion(insertion, !disabled, draftKey, onInserted, inputRef)
  const [refusal, setRefusal] = useState<string | null>(null)
  const refuse = (refused: File[]) => setRefusal(`Pi takes images and videos only, not ${refused.map((file) => file.name || "this file").join(", ")}`)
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
    if (textDialog?.method === "editor" && textDialog.prefill) inputRef.current?.updateText(() => textDialog.prefill ?? "")
  }, [textDialog, inputRef])

  const submit = async (submitted: PiSubmit): Promise<SendOutcome> => await onSubmit(submitted) ?? "sent"

  const submitPrompt = async (images: Attachment[], prompt: Omit<PiSubmit, "images">): Promise<SendOutcome> => {
    // Into a running turn it is no `send` of the performance records: its first output waits for the step the model is in
    const isSend = !running
    if (isSend) startInteraction("send")
    let readImages: AttachedImage[]
    try {
      readImages = await Promise.all(images.map(imageOf))
    } catch (reason) {
      if (isSend) cancelInteraction("send")
      setRefusal(`Could not read an attached image: ${describeError(reason)}`)
      return "refused"
    }
    return submit({ ...prompt, images: readImages })
  }

  const handleSend = (message: ComposerMessage): SendAnswer => {
    const mentions = message.attachments.filter(({ url }) => url.startsWith(PASTED_VIDEO_SCHEME)).map(({ url }) => `@${url.slice(PASTED_VIDEO_SCHEME.length)}`)
    const withMentions = (text: string) => [text, ...mentions].filter(Boolean).join(" ")
    const textWithoutComments = withMentions(message.textWithoutComments)
    const mode: QueueMode = message.isFollowUp ? "followUp" : "steer"
    const images = imagesAmong(message.attachments)
    const refuseImages = (what: string) => {
      setRefusal(imageRefusal(what))
      return REFUSED
    }
    if (textDialog) {
      if (images.length > 0) return refuseImages("An answer")
      // Enter meant for the waiting comments must not answer the question with nothing
      if (!textWithoutComments.trim()) return REFUSED
      onAnswerDialog(textDialog.id, { value: textWithoutComments })
      return { leavesOut: ["comments"], outcome: "sent" }
    }
    const action = composerAction(withMentions(message.typed), textWithoutComments)
    if (action.kind !== "prompt" && images.length > 0) return refuseImages(action.kind === "compact" ? "/compact" : "A shell command")
    setRefusal(null)
    if (action.kind === "bash") return { leavesOut: ["chips", "comments"], outcome: submit({ action, images: [], mode }) }
    if (action.kind === "compact") return { leavesOut: ["comments"], outcome: submit({ action, images: [], mode }) }
    const hasComments = message.text !== message.textWithoutComments
    // Read before the send, which moves this session within the inbox
    const next = message.opensNext && threadId ? findNeighbour(1) : null
    const outcome = submitPrompt(images, {
      action: { kind: "prompt", text: withMentions(message.text) },
      mode,
      ...(hasComments && { textWithoutComments }),
    })
    if (next) void openOnceSent(outcome, next)
    return { outcome }
  }

  const handleAbort = async () => {
    const restored = await onAbort()
    if (restored.length > 0) inputRef.current?.updateText((current) => [...restored, current].filter(Boolean).join("\n\n"))
  }

  /** Null for the chat docked at a document, whose tab must stay. */
  const piItem = enclosingTab && itemOf(enclosingTab.tab, "pi")
  const isUploading = () => inputRef.current?.isUploading() ?? false
  const isComposerEmpty = () => !composerDraftText(draftKey).trim() && stagedChips(draftKey).length === 0 && !isUploading() && (inputRef.current?.attachments().length ?? 0) === 0

  const threadId = piItem?.pi?.threadId
  const shownThreadId = useRef<string | null | undefined>(undefined)
  useEffect(() => {
    shownThreadId.current = threadId
    return () => { shownThreadId.current = undefined }
  }, [threadId])

  /** The inbox's next (1) or previous (-1) session; from a session the inbox does not list, the first or the last. */
  const findNeighbour = async (step: 1 | -1): Promise<SessionRow | undefined> => {
    const inbox = await inboxOrder()
    const index = inbox.findIndex((row) => row.key === threadId)
    return index < 0 ? (step > 0 ? inbox[0] : inbox.at(-1)) : inbox[index + step]
  }
  const openSession = (target: SessionRow | undefined) => {
    // Leaving the session would lose an upload started meanwhile
    if (target && !isUploading()) enclosingTab?.setWorkspaceItem(threadItem(target.thread, null))
  }
  /** Stays when the send was refused, and when the user left or typed on meanwhile. */
  const openOnceSent = async (sending: Promise<SendOutcome>, next: Promise<SessionRow | undefined>) => {
    const [outcome, target] = await Promise.all([sending, next])
    const isStillHere = shownThreadId.current === threadId
    if (outcome !== "refused" && isStillHere && isComposerEmpty()) openSession(target)
  }

  // Before `ChatInput`'s own keys: open menus and dialogs take Escape first through their escape layers, so a free Escape aborts the run
  const handleKeyDownCapture = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.nativeEvent.isComposing) return
    // React also passes on the keys of a dialog opened from the composer row, which lies elsewhere in the page
    if (!event.currentTarget.contains(event.target as Node)) return
    // An open dialog of the agent takes every Enter
    const isInboxKey = event.key === "Enter" && (event.ctrlKey || event.altKey) && !event.metaKey && !event.shiftKey && piItem && !dialog
    // Held on, the key must neither leave the session just messaged nor send the draft of the one it opened
    if (isInboxKey && (event.repeat || isComposerEmpty())) {
      event.preventDefault()
      event.stopPropagation()
      if (!event.repeat) void findNeighbour(event.altKey ? -1 : 1).then(openSession)
      return
    }
    const isPlainEnter = event.key === "Enter" && !event.ctrlKey && !event.altKey && !event.metaKey && !event.shiftKey && !event.repeat
    const isInEditor = (event.target as Element).closest(".cm-editor") !== null
    if (onEmptyEnter && isPlainEnter && isInEditor && !dialog && isComposerEmpty()) {
      event.preventDefault()
      event.stopPropagation()
      onEmptyEnter()
      return
    }
    // An open mode closes before the turn stops, except from a window, whose Escape no mode takes
    const isForMode = isModeOpen() && !isInWindow(event.target)
    if (event.key === "Escape" && running && !isForMode) {
      event.preventDefault()
      event.stopPropagation()
      void handleAbort()
    }
  }

  const { [RUNNING_PROCESSES_STATUS]: runningProcesses, ...otherStatusLines } = statusLines
  const statuses = Object.entries(otherStatusLines)

  return (
    <div onKeyDownCapture={handleKeyDownCapture}>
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
        canOpenNext={!!threadId}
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
          ? <span className="flex min-w-0 items-center">{leading}<button type="button" onClick={() => openAgentTerminal(sessionKey)} className="flex min-w-0 items-center gap-1 rounded px-1 text-xs text-ink-faint hover:bg-hover hover:text-ink transition-colors"><Loader2 className="h-3 w-3 shrink-0 animate-spin text-[var(--md-link)]" /><span className="truncate">{runningProcesses}</span></button></span>
          : leading}
        trailing={trailing}
      />
    </div>
  )
}
