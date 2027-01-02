// The message box shared by chats and agent threads: draft editor, attachments, staged chips and comments, completions and pickers.
"use client"

import { forwardRef, memo, useCallback, useImperativeHandle, useRef, useState, type ElementType, type ReactNode } from "react"
import { motion } from "framer-motion"
import { Pencil } from "lucide-react"
import { StatusDot } from "@/components/ui/StatusDot"
import { useIsBackendDown } from "@/hooks/useConnectionState"
import type { Attachment } from "@/lib/domain/types"
import { AttachmentPreview } from "@/features/conversation/preview/AttachmentPreview"
import { AttachmentChip, InactiveAttachments, type ContextAttachment } from "./AttachmentChip"
import { CompletionMenu, useCompletions, useDraftPicker, type CompleteDraft, type DraftPicker } from "./CompletionMenu"
import { ErrorText } from "@/components/ui/ErrorText"
import { InlineConfirm } from "@/components/ui/InlineConfirm"
import { COMPOSER_CARD_CLASS, ComposerSendButton } from "@/components/ui/Composer"
import { ComposerMicButton } from "@/components/ui/ComposerMicButton"
import { ComposerEditor, type ComposerEditorHandle, type SubmitKey } from "@/components/ui/ComposerEditor"
import { AttachMenu } from "./ComposerControls"
import { DrawingAttach, type DrawingMode } from "./DrawingAttach"
import { useDraftAttachments, type StoreFile } from "./useDraftAttachments"
import { useComposerDraft } from "./useComposerDraft"
import { commentsFor, takeComments, useComments } from "@/components/content/passages/commentStore"
import { CommentTray } from "@/components/content/passages/CommentTray"
import { commentsMessage } from "@/components/content/passages/passage"
import { largePasteChip, useComposerChips, withChips } from "./composerChips"
import { TextChip } from "./TextChip"

/** A submitted draft. */
export interface ComposerMessage {
  /** The typed text, the staged chips and the waiting comments, blank-line separated. */
  text: string
  textWithoutComments: string
  /** The typed text alone. */
  typed: string
  attachments: Attachment[]
  /** Submitted with Alt+Enter. */
  isFollowUp: boolean
  /** Submitted with Ctrl+Enter. */
  opensNext: boolean
}

export type SendOutcome = "sent" | "sentWithoutComments" | "refused"

export interface SendAnswer {
  /** Staged parts that are not sent, whatever the outcome: they never leave the composer. */
  leavesOut?: readonly ("chips" | "comments")[]
  /** Refused, also by a rejection: the draft comes back ahead of what was typed meanwhile. */
  outcome: SendOutcome | Promise<SendOutcome>
}

interface ChatInputProps {
  chatId: string
  /** Conversation the unsent draft is kept for, none keeps it in memory only. */
  draftKey?: string | null
  /** No answer means the whole message was sent. */
  onSend: (message: ComposerMessage) => SendAnswer | void
  disabled?: boolean
  extracting?: boolean
  isStreaming?: boolean
  onCancel?: () => void
  /** Enter and the send button submit while streaming too, the button stops only with an empty draft. */
  sendWhileStreaming?: boolean
  /** Whether Ctrl+Enter opens the next session, which the send button then names. */
  canOpenNext?: boolean
  slug?: string | null
  placeholder?: string
  /** Suggestions while typing. */
  complete?: CompleteDraft
  /** A line under the suggestions for a draft, e.g. that some still load. Pass a stable function. */
  completionNote?: (text: string) => string | undefined
  onType?: () => void
  /** Names a typed `/<name>` is highlighted as a command for. */
  commandNames?: readonly string[]
  /** A choice the draft filters (a Pi extension's `select`), shown instead of suggestions. Enter picks, never sends, while set. */
  picker?: DraftPicker
  /** Mode note under the draft. */
  hint?: string
  /** Attachments of earlier messages, shown as chips before the draft's own. */
  context?: ChatContext
  /** Extra entries of the "+" menu after the built-in ones. */
  attachMenuItems?: AttachMenuItem[]
  /** Extra controls of the action row after the "+" menu, e.g. the folder a Pi session starts in. */
  leading?: ReactNode
  /** Extra controls or readouts right before the dictation button, e.g. a session's cost. */
  trailing?: ReactNode
  /** Stores pasted, dropped and attached videos, without it they upload like other files. */
  storeVideo?: StoreFile
  /** Whether a file other than a video for `storeVideo` may be attached; one that may not is reported to `onRefused`. */
  accept?: (file: File) => boolean
  onRefused?: (files: File[]) => void
  /** Gets each stored attachment the user takes out of the draft. Pass a stable function. */
  onDiscardAttachment?: (attachment: Attachment) => void
}

/** Attachments already in the chat with their context actions. */
export interface ChatContext {
  attachments: ContextAttachment[]
  onToggleActive: (messageIndex: number, attachmentName: string) => void
  onRemove: (messageIndex: number, attachmentName: string) => void
  onOpen: (messageIndex: number, attachment: Attachment) => void
}

export interface AttachMenuItem {
  label: string
  icon: ElementType
  onClick: () => void
}

export interface ChatInputHandle {
  addAttachment: (att: Attachment) => void
  /** Without uploads still running. */
  attachments: () => Attachment[]
  /** Running uploads are lost when the composer unmounts. */
  isUploading: () => boolean
  /** Also focuses the input. */
  updateText: (update: (current: string) => string) => void
  addFiles: (files: File[]) => void
  focus: () => void
}

const SENT: SendAnswer = { outcome: "sent" }

export const ChatInput = memo(forwardRef<ChatInputHandle, ChatInputProps>(function ChatInput({
  chatId,
  draftKey = null,
  onSend,
  disabled,
  extracting,
  isStreaming,
  onCancel,
  sendWhileStreaming = false,
  canOpenNext = false,
  slug = null,
  placeholder,
  complete,
  completionNote,
  onType,
  commandNames,
  picker,
  hint,
  context,
  attachMenuItems = [],
  leading,
  trailing,
  storeVideo,
  accept,
  onRefused,
  onDiscardAttachment,
}, ref) {
  const drafts = useDraftAttachments(chatId, slug, draftKey, onDiscardAttachment)
  const { attachments, upload } = drafts
  const isUploading = drafts.pendingUploads.length > 0
  const editorRef = useRef<ComposerEditorHandle>(null)
  const showInEditor = useCallback((draft: string) => editorRef.current?.show(draft), [])
  const { text, readText, setText, typeText } = useComposerDraft(draftKey, showInEditor)
  const chips = useComposerChips(draftKey)
  // No comment is ever kept for the empty recipient
  const commentsKey = draftKey ?? ""
  const hasComments = useComments(commentsKey).length > 0
  const [drawing, setDrawing] = useState<DrawingMode | null>(null)
  const isBackendDown = useIsBackendDown()

  const completions = useCompletions(complete, editorRef, completionNote)
  const focusDraft = useCallback(() => editorRef.current?.focus(), [])
  const clearDraft = () => setText("")
  const draftPicker = useDraftPicker(picker, text, focusDraft, clearDraft)

  const takeFiles = useCallback((files: File[]) => {
    const refused: File[] = []
    for (const file of files) {
      if (storeVideo && file.type.startsWith("video/")) upload(file, file.name || "video", storeVideo)
      else if (accept && !accept(file)) refused.push(file)
      else upload(file, file.name)
    }
    if (refused.length > 0) onRefused?.(refused)
  }, [storeVideo, accept, onRefused, upload])

  useImperativeHandle(ref, () => ({
    addAttachment: drafts.add,
    attachments: () => attachments,
    isUploading: () => isUploading,
    updateText: (update) => {
      setText(update)
      requestAnimationFrame(() => editorRef.current?.focus())
    },
    addFiles: takeFiles,
    focus: () => editorRef.current?.focus(),
  }), [drafts.add, attachments, isUploading, setText, takeFiles])

  const handleTyping = (typed: string, caret: number) => {
    onType?.()
    if (picker) {
      // The picker's next key acts on the rows this text leaves, so they cannot wait for the next frame
      setText(typed)
      return
    }
    typeText(typed)
    completions.request(typed, caret)
  }

  const submit = (key: SubmitKey) => {
    const typed = readText().trim()
    if (drafts.extractionChoice || isUploading || (!typed && attachments.length === 0 && chips.chips.length === 0 && !hasComments)) return
    completions.close()
    const textWithoutComments = withChips(typed, chips.chips)
    const comments = commentsMessage(commentsFor(commentsKey))
    const message = [textWithoutComments, comments].filter(Boolean).join("\n\n")
    const { leavesOut = [], outcome } = onSend({ text: message, textWithoutComments, typed, attachments, isFollowUp: key === "altEnter", opensNext: key === "ctrlEnter" }) ?? SENT
    if (outcome === "refused") return
    const returnUnsent = takeDraft(typed, leavesOut)
    if (outcome !== "sent") void Promise.resolve(outcome).then(returnUnsent, () => returnUnsent("refused"))
  }

  /** Empty the composer but for `leavesOut`; the returned function puts back what the outcome of the send did not take. */
  const takeDraft = (typed: string, leavesOut: NonNullable<SendAnswer["leavesOut"]>) => {
    const takenComments = leavesOut.includes("comments") ? null : takeComments(commentsKey)
    const takenChips = leavesOut.includes("chips") ? [] : chips.chips
    if (takenChips.length > 0) chips.clear()
    setText("")
    drafts.clear()
    return (outcome: SendOutcome) => {
      if (outcome === "sent") return
      takenComments?.restore()
      if (outcome === "sentWithoutComments") return
      setText((current) => [typed, current].filter(Boolean).join("\n\n"))
      chips.restore(takenChips)
      drafts.restore(attachments)
    }
  }

  // Escape layers (completion menu, dialogs) take Escape first, the editor blurs on a free one
  const handleKeyDown = (event: KeyboardEvent) => draftPicker.handleKey(event) || completions.handleKey(event)
  const submitByKey = (key: SubmitKey) => {
    if (!submitBlocked) submit(key)
  }

  // While the backend is down files are ignored: the user still has them, and the status line names the outage
  const handlePaste = (e: React.ClipboardEvent) => {
    const videos = storeVideo ? [...e.clipboardData.files].filter((file) => file.type.startsWith("video/")) : []
    if (videos.length > 0) {
      e.preventDefault()
      if (!isBackendDown) takeFiles(videos)
      return
    }
    const refused = accept ? [...e.clipboardData.files].filter((file) => !accept(file)) : []
    if (refused.length > 0) {
      e.preventDefault()
      onRefused?.(refused)
      return
    }
    for (const item of e.clipboardData.items) {
      if (item.type.startsWith("image/")) {
        e.preventDefault()
        const blob = item.getAsFile()
        if (!blob) continue
        if (!isBackendDown) upload(blob, blob.name || `pasted-image.${item.type.split("/")[1] || "png"}`)
        return
      }
    }
    const pasted = largePasteChip(e.clipboardData.getData("text/plain"))
    if (pasted) {
      e.preventDefault()
      chips.stage(pasted)
    }
  }

  const handleDragOver = (e: React.DragEvent) => {
    if (storeVideo && e.dataTransfer.types.includes("Files")) e.preventDefault()
  }
  const handleDrop = (e: React.DragEvent) => {
    if (!storeVideo || e.dataTransfer.files.length === 0) return
    // Else the editor reads the files into the draft
    e.preventDefault()
    if (!isBackendDown) takeFiles([...e.dataTransfer.files])
  }

  const contextChip = ({ messageIndex, attachment }: ContextAttachment) => context && (
    <AttachmentChip
      key={`${messageIndex}-${attachment.name}`}
      attachment={attachment}
      onOpen={() => context.onOpen(messageIndex, attachment)}
      onRemove={() => context.onRemove(messageIndex, attachment.name)}
      onToggleActive={() => context.onToggleActive(messageIndex, attachment.name)}
    />
  )
  const activeContext = context?.attachments.filter(({ attachment }) => attachment.active) ?? []
  const inactiveContext = context?.attachments.filter(({ attachment }) => !attachment.active) ?? []
  const canSend = !picker && (text.trim().length > 0 || attachments.length > 0 || chips.chips.length > 0 || hasComments)
  const submitBlocked = Boolean(extracting) || (Boolean(isStreaming) && !sendWhileStreaming) || drafts.extractionChoice !== null || isBackendDown
  const answerExtraction = (extract: boolean) => {
    if (drafts.extractionChoice) drafts.chooseExtraction(drafts.extractionChoice.name, extract)
    editorRef.current?.focus()
  }
  const showStop = Boolean(isStreaming) && !(sendWhileStreaming && canSend)
  const menuItems: (AttachMenuItem & { iconClassName?: string })[] = [
    ...attachMenuItems,
    { label: "Drawing", icon: Pencil, onClick: () => setDrawing("attach") },
    // Its output is a markdown file: offered only where the composer takes one
    ...(!accept || accept(new File([], "drawing-ocr.md", { type: "text/markdown" })) ? [{ label: "Drawing (OCR)", icon: Pencil, onClick: () => setDrawing("ocr"), iconClassName: "text-ink" }] : []),
  ]

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} data-composer className="pointer-events-auto mx-auto w-full max-w-2xl">
      <CommentTray recipient={commentsKey} className="relative z-10 mb-2" />
      {((context?.attachments.length ?? 0) > 0 || attachments.length > 0 || isUploading || chips.chips.length > 0) && (
        <div className="relative z-10 mb-2 flex flex-wrap gap-1.5">
          {activeContext.map(contextChip)}
          {attachments.map((attachment) => (
            <AttachmentChip
              key={attachment.name}
              attachment={attachment}
              onOpen={() => void drafts.openPreview(attachment)}
              onRemove={() => drafts.remove(attachment.name)}
            />
          ))}
          {drafts.pendingUploads.map(({ id, attachment }) => (
            <AttachmentChip key={`upload-${id}`} attachment={attachment} uploading onRemove={() => drafts.cancelUpload(id)} />
          ))}
          {chips.chips.map((chip) => <TextChip key={chip.id} chip={chip} onChange={(text) => chips.update(chip.id, text)} onRemove={() => chips.remove(chip.id)} />)}
          {inactiveContext.length > 0 && (
            <InactiveAttachments count={inactiveContext.length}>{inactiveContext.map(contextChip)}</InactiveAttachments>
          )}
        </div>
      )}
      <ErrorText className="mb-2">{drafts.uploadError}</ErrorText>
      {drafts.extractionChoice && (
        <InlineConfirm
          question={`Extract the text of ${drafts.extractionChoice.name} with MinerU?`}
          onYes={() => answerExtraction(true)}
          onNo={() => answerExtraction(false)}
        />
      )}

      <div onDragOver={handleDragOver} onDropCapture={handleDrop} className={COMPOSER_CARD_CLASS}>
          {picker ? (
            <CompletionMenu
              label={picker.label}
              items={draftPicker.items}
              activeIndex={draftPicker.activeIndex}
              onHover={draftPicker.setActiveIndex}
              onApply={(item) => draftPicker.pick(item.key)}
              emptyText="No matches"
            />
          ) : (
            <CompletionMenu
              items={completions.items}
              note={completions.note}
              activeIndex={completions.activeIndex}
              onHover={completions.setActiveIndex}
              onApply={completions.apply}
            />
          )}
          {isBackendDown && (
            <p role="status" className="mb-1 flex items-center gap-1.5 text-xs text-ink-subtle">
              <StatusDot tone="error" />
              Backend unreachable: sending and uploading are paused
            </p>
          )}
          <ComposerEditor
            ref={editorRef}
            value={text}
            onChange={handleTyping}
            onSubmit={submitByKey}
            onKeyDown={handleKeyDown}
            onBlur={completions.close}
            onPaste={handlePaste}
            disabled={disabled && !isStreaming}
            label="Message"
            placeholder={placeholder}
            commandNames={commandNames}
          />
          {hint && <p className="mt-1 text-xs text-ink-muted">{hint}</p>}
          <div className="mt-2 flex items-center justify-between">
            <div className="-ml-1.5 flex min-w-0 items-center gap-0.5">
              <AttachMenu items={menuItems} disabled={disabled || isBackendDown} />
              {leading}
            </div>
            <div className="flex items-center gap-0.5">
              {trailing}
              <ComposerMicButton value={readText} onValueChange={setText} disabled={disabled || isBackendDown} />
              <ComposerSendButton isStreaming={showStop} busy={extracting || isUploading} ready={canSend && !disabled && !isBackendDown} hasFollowUp={sendWhileStreaming} canOpenNext={canOpenNext} onStop={onCancel} onSend={() => submit("enter")} />
            </div>
          </div>
        </div>
      <DrawingAttach
        mode={drawing}
        chatId={chatId}
        slug={slug}
        onClose={() => setDrawing(null)}
        onAttach={drafts.add}
        onUpload={(file) => takeFiles([file])}
      />
      <AttachmentPreview attachment={drafts.preview} browsing={drafts.imageBrowsing} onClose={drafts.closePreview} onContentChange={drafts.editPreview} />
    </motion.div>
  )
}))
