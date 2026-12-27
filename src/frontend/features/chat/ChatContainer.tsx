/**
 * The chat view: the pairs on the shared `ConversationColumn`, the floating composer and the attachment preview.
 * - A reveal is settled once, for its own chat; its search hit opens the answer's reasoning in the same commit, as the hit may lie there
 * - While the saved history is missing the composer does not send; a failed load is told in the column with a retry
 * - For the performance records it marks when an opened chat, a sent message and its answer's first output are painted (`@/lib/perf`)
 * - Trap: settled pairs need equal props on every streamed frame, else the whole conversation re-renders per token
 */
"use client"

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { loadMarkdownRenderer } from "@/components/content/markdown/loadRenderer"
import { Passages } from "@/components/content/passages/Passages"
import type { Message, Attachment } from "@/lib/domain/types"
import { LoadFailure } from "@/components/ui/DocumentLoadState"
import { ChatInput, type AttachMenuItem, type ChatContext, type ChatInputHandle } from "@/features/conversation/composer/ChatInput"
import { AttachmentPreview } from "@/features/conversation/preview/AttachmentPreview"
import { GitFork } from "lucide-react"
import { REPLY, readAnswerPassage } from "@/features/conversation/answerPassage"
import { ConversationColumn, scrollToTurn, type ConversationReveal, type ConversationTurn } from "@/features/conversation/ConversationColumn"
import { currentRange, scrollToRange, useTextHighlights, type TextHighlight, type TextMatcher } from "@/features/conversation/useTextHighlights"
import { TurnEditsPaused } from "@/features/conversation/TurnQuestion"
import { useConversationRecording, useSendWatch } from "@/features/conversation/useConversationRecording"
import { useTabActive } from "@/contexts/TabContext"
import { answerText } from "@/lib/answerSegments"
import { ChatPairBody, chatPairPreview, pairLabel } from "./ChatPair"
import { findAttachment } from "@/features/chat/attachments"
import { keyPairs, pairMessages, type Pair } from "@/lib/domain/pairs"
import { cancelInteraction, interactionPainted, startInteraction } from "@/lib/perf"
import { ComposerDock, useComposerDock } from "@/features/conversation/ComposerDock"
import { ToolsMenu } from "./ToolsMenu"
import { useChatSkills } from "./useChatSkills"

/** A search hit in a pair: the `ordinal`-th match of `query` in its question or answer text, as the chat search counts it. */
export interface ChatRevealHit {
  query: string
  role: "user" | "assistant"
  ordinal: number
}

/**
 * Asks the chat of `historyFile` to open and scroll to one question, the column's `reveal` by pair; a new `seq` re-fires it for the same index.
 * With a `hit` it scrolls to the match and paints the query's matches until a reveal without one, or another chat.
 */
export interface ChatReveal {
  historyFile: string | null
  qaIndex: number | null
  hit?: ChatRevealHit | null
  seq: number
}

/** The chat search's matching: the query verbatim, case-insensitive (`ChatStore.search`). */
const chatMatcher: TextMatcher = (query) => {
  if (!query) return null
  const pattern = new RegExp(query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi")
  return (text) => [...text.matchAll(pattern)].map((match) => ({ start: match.index, end: match.index + match[0].length }))
}

/** The `data-chat-text` of a pair's question or answer. */
const chatTextId = (globalIndex: number, role: ChatRevealHit["role"]) => `${globalIndex}:${role}`

/** The painted query of a revealed hit in the pair whose question is at message `globalIndex`. */
function chatHighlight(hit: ChatRevealHit, globalIndex: number): TextHighlight {
  return { name: "chat-search", query: hit.query, matcher: chatMatcher, attribute: "data-chat-text", current: { value: chatTextId(globalIndex, hit.role), ordinal: hit.ordinal } }
}

/** What the chat does with its attachments: composer chips and the previews of message attachments. */
export interface AttachmentActions {
  onToggleActive: (messageIndex: number, attachmentName: string) => void
  onRemove: (messageIndex: number, attachmentName: string) => void
  onContentChange: (messageIndex: number, attachmentName: string, newContent: string, base?: string) => void | Promise<string | void>
  /** Re-read the reference `path`, so its preview shows the file as it is now. */
  onPreviewOpen: (path: string) => Promise<void>
}

export interface ChatContainerProps {
  chatId: string
  /** Conversation the composer keeps its unsent text for, see `ChatInput`. */
  draftKey?: string | null
  /** The saved history shown, null for an unsaved chat: only a reveal for it applies here. */
  historyFile?: string | null
  messages: Message[]
  /** The chat's saved history has not arrived, also after a failed load: its empty `messages` must not show the empty state, and nothing is sent. */
  historyLoading?: boolean
  /** Why the saved history could not be loaded, shown in place of the pairs. */
  loadFailure?: { message: string; onRetry: () => void } | null
  isStreaming: boolean
  /** False refuses the message: the composer keeps it. */
  onSend: (text: string, attachments: Attachment[]) => void | boolean
  onCancel: () => void
  /** Replace the pair whose question is at message `index`, and every later one, by the edited `text`. Unset -> no edit. */
  onEditPair?: (index: number, text: string) => void
  onBranch?: (qaIndex: number) => void
  reveal?: ChatReveal
  branchMessageIdx?: number | null
  slug?: string | null
  extracting?: boolean
  chatInputRef?: React.RefObject<ChatInputHandle | null>
  /** Context actions of the chat's attachments (composer chips and previews). */
  attachmentActions?: AttachmentActions
  /** Extra entries of the composer's "+" menu. */
  attachMenuItems?: AttachMenuItem[]
  /** Extra controls of the composer's action row, after the "+" menu. */
  composerLeading?: ReactNode
  /** Note under the draft, e.g. why the last attach failed. */
  composerNotice?: string
}

/** A pair as the column's turn. */
interface ChatTurn extends ConversationTurn {
  pair: Pair
}

/** Keys of `pairs` that survive the delete of an earlier pair, see `keyPairs`. */
function usePairKeys(pairs: Pair[]): string[] {
  const [state, setState] = useState(() => ({ pairs, ...keyPairs(pairs) }))
  if (state.pairs === pairs) return state.keys
  const next = { pairs, ...keyPairs(pairs, state) }
  setState(next)
  return next.keys
}

/** `entries`, or the last list while it holds the same `(messageIndex, attachment)` pairs: a streamed frame skips the composer. */
function useKeptWhileSame(entries: ChatContext["attachments"]): ChatContext["attachments"] {
  const [kept, setKept] = useState(entries)
  if (entries.length === kept.length && entries.every((entry, i) => entry.messageIndex === kept[i].messageIndex && entry.attachment === kept[i].attachment)) return kept
  setKept(entries)
  return entries
}

/** Whether the model gave text, reasoning or a tool call: `answer.content` holds the reasoning too. */
function hasModelOutput(answer: Message | undefined): boolean {
  return answer?.role === "assistant" && (answer.content.trim() !== "" || Boolean(answer.tool_calls?.length))
}

/** Where a branched chat left its parent: after the pair it branched at. */
function BranchSeparator({ at }: { at: number }) {
  return (
    <div role="separator" className="flex items-center gap-2 mx-3 my-3">
      <GitFork className="h-3.5 w-3.5 shrink-0 text-ink-subtle" aria-hidden="true" />
      <span className="text-[10px] font-medium text-ink-muted tabular-nums">branched@{at}</span>
      <div className="flex-1 h-px bg-divider-strong" />
    </div>
  )
}

export function ChatContainer({
  chatId,
  draftKey,
  historyFile = null,
  messages,
  historyLoading = false,
  loadFailure = null,
  isStreaming,
  onSend,
  onCancel,
  onEditPair,
  onBranch,
  reveal,
  branchMessageIdx,
  slug = null,
  extracting,
  chatInputRef,
  attachmentActions,
  attachMenuItems,
  composerLeading,
  composerNotice,
}: ChatContainerProps) {
  const skills = useChatSkills()
  // While the saved chat or the first answer is on its way
  const isEmpty = messages.length === 0 && !historyLoading
  useEffect(() => { if (!isEmpty) loadMarkdownRenderer() }, [isEmpty])

  // The chat whose first message was sent here: only that move to the bottom animates, a loading history jumps
  const [launchedChatId, setLaunchedChatId] = useState<string | null>(null)
  const [previewTarget, setPreviewTarget] = useState<{ messageIndex: number; name: string } | null>(null)
  const previewAttachment = previewTarget ? findAttachment(messages[previewTarget.messageIndex], previewTarget.name) ?? null : null
  // Bumped on send: the column follows the end again
  const [followSeq, setFollowSeq] = useState(0)
  // Held here, not in the column that remounts per chat: wide mode stays when another chat opens
  const [wide, setWide] = useState(false)

  const pairs = useMemo(() => pairMessages(messages), [messages])
  // Read when an edit is submitted: a count handed to each pair would change for every settled pair on each send
  const pairsRef = useRef(pairs)
  useLayoutEffect(() => { pairsRef.current = pairs }, [pairs])
  const laterTurnsOf = useCallback((index: number) => pairsRef.current.filter((pair) => pair.globalIndex > index).length, [])

  const sendWatch = useSendWatch()
  useConversationRecording(sendWatch, {
    // The tab manager reports an empty chat, as the start page it is
    surface: isEmpty ? null : "chat",
    messageCount: historyLoading ? undefined : messages.length,
    isStreaming,
    isTurnRunning: isStreaming,
    ownMessage: pairs.length,
    question: pairs.length,
    // Text outside a stream is no output: attachments that could not be read are told in the answer too
    hasOutput: isStreaming && hasModelOutput(messages.at(-1)),
  })
  const isInFront = useTabActive()
  const isOpened = historyFile !== null && !historyLoading
  const hasLoadFailed = loadFailure !== null
  useEffect(() => {
    if (!isInFront || historyFile === null) return
    if (hasLoadFailed) cancelInteraction("open_chat")
    else if (isOpened) interactionPainted("open_chat", "complete", { key: historyFile, count: messages.length })
  }, [isInFront, historyFile, hasLoadFailed, isOpened, messages.length])

  const keys = usePairKeys(pairs)
  const turns = useMemo(() => pairs.map((pair, index): ChatTurn => ({
    key: keys[index],
    label: pairLabel(pair.user),
    live: isStreaming && index === pairs.length - 1,
    pair,
  })), [pairs, keys, isStreaming])
  // A reveal is settled once, when its own chat has loaded: there its pair's key, or nothing when the pair does not exist.
  // Another chat's reveal never applies here, and a settled one does not wait for later messages
  const [settled, setSettled] = useState<{ seq: number | null; historyFile: string | null; reveal: ConversationReveal | null; highlight: TextHighlight | null }>({ seq: null, historyFile, reveal: null, highlight: null })
  if (settled.historyFile !== historyFile) {
    setSettled({ seq: settled.seq, historyFile, reveal: null, highlight: null })
  } else if (reveal && historyFile !== null && reveal.historyFile === historyFile && reveal.seq !== settled.seq && !historyLoading) {
    const turn = reveal.qaIndex === null ? undefined : turns[reveal.qaIndex]
    const highlight = turn && reveal.hit ? chatHighlight(reveal.hit, turn.pair.globalIndex) : null
    const key = turn?.key
    setSettled({
      seq: reveal.seq,
      historyFile,
      highlight,
      reveal: key === undefined ? null : {
        key,
        seq: reveal.seq,
        scroll: highlight ? (root) => {
          const range = currentRange(root, highlight)
          if (!range) return scrollToTurn(root, key)
          scrollToRange(root, range)
          return true
        } : undefined,
      },
    })
  }
  const current = settled.historyFile === historyFile ? settled : null
  const columnReveal = current?.reveal ?? null
  const revealedTextId = current?.highlight?.current?.value
  const scrollRef = useRef<HTMLDivElement>(null)
  useTextHighlights(scrollRef, current?.highlight ?? null)

  // A chat known to be empty lifts the composer to just below the column's middle. A loading one keeps it at the bottom
  const dock = useComposerDock(isEmpty)
  const { mountColumn } = dock
  const [column, setColumn] = useState<HTMLDivElement | null>(null)

  // Neovim starts from the text it is given, so a text preview waits for the fresh file. PDFs and images open at once and update.
  const onPreviewOpen = attachmentActions?.onPreviewOpen
  const openPreview = useCallback(async (messageIndex: number, attachment: Attachment) => {
    const reread = attachment.vaultPath ? onPreviewOpen?.(attachment.vaultPath) : undefined
    if (attachment.content != null) await reread
    setPreviewTarget({ messageIndex, name: attachment.name })
  }, [onPreviewOpen])

  // Sending re-pins to bottom so the new answer streams into view
  const handleSend = useCallback((text: string, attachments: Attachment[]) => {
    if (historyLoading) return false
    startInteraction("send")
    sendWatch.start()
    if (onSend(text, attachments) === false) {
      sendWatch.end()
      return false
    }
    setFollowSeq((seq) => seq + 1)
    if (messages.length === 0) setLaunchedChatId(chatId)
    return true
  }, [historyLoading, onSend, messages.length, chatId, sendWatch])

  // Not while `extracting`, which blocks the send by itself: a disabled editor would lose the focus on every send
  const composerDisabled = isStreaming || historyLoading
  // Kept across renders: the composer is memoized
  const toolsMenu = useMemo(() => <ToolsMenu disabled={composerDisabled} />, [composerDisabled])

  // An open preview of a removed message closes with it
  const handleEdit = useMemo(() => onEditPair && ((index: number, text: string) => {
    setPreviewTarget((target) => (target && target.messageIndex >= index ? null : target))
    setFollowSeq((seq) => seq + 1)
    onEditPair(index, text)
  }), [onEditPair])

  const attachments = useKeptWhileSame(messages.flatMap((m, messageIndex) => (m.attachments ?? []).map((attachment) => ({ messageIndex, attachment }))))
  const context = useMemo<ChatContext | undefined>(
    () => attachmentActions && {
      attachments,
      onToggleActive: attachmentActions.onToggleActive,
      onRemove: attachmentActions.onRemove,
      onOpen: (messageIndex, attachment) => void openPreview(messageIndex, attachment),
    },
    [attachmentActions, attachments, openPreview],
  )

  // Settled pairs get equal props each streamed frame, send of another pair, so the column skips them
  const renderPreview = (turn: ChatTurn) => chatPairPreview({
    user: turn.pair.user,
    assistant: turn.pair.assistant,
    globalIndex: turn.pair.globalIndex,
    onAttachmentClick: openPreview,
  })
  const previewText = (turn: ChatTurn) => answerText(turn.pair.assistant.content)
  const searchText = (turn: ChatTurn) => `${turn.pair.user.content}\n\n${answerText(turn.pair.assistant.content)}`
  const renderBody = (turn: ChatTurn, _index: number, collapse: (() => void) | undefined) => (
    <ChatPairBody
      user={turn.pair.user}
      assistant={turn.pair.assistant}
      globalIndex={turn.pair.globalIndex}
      qaIndex={turn.pair.qaIndex}
      isStreaming={turn.live}
      onCollapse={collapse}
      onAttachmentClick={openPreview}
      onEdit={handleEdit}
      laterTurnsOf={laterTurnsOf}
      onBranch={onBranch}
      reasoningRevealSeq={revealedTextId === chatTextId(turn.pair.globalIndex, "assistant") ? columnReveal?.seq : undefined}
    />
  )
  const renderAfter = (turn: ChatTurn) => (branchMessageIdx != null && turn.pair.qaIndex === branchMessageIdx ? <BranchSeparator at={branchMessageIdx} /> : null)

  return (
    <div className="absolute inset-0 flex">
      <div ref={mountColumn} className="flex-1 min-w-0 flex flex-col relative">
        {/* Another chat opens at its end again. No pair is edited while a reply streams or a send is prepared */}
        <TurnEditsPaused.Provider value={isStreaming || Boolean(extracting)}>
          <ConversationColumn
            key={chatId}
            turns={turns}
            renderPreview={renderPreview}
            previewText={previewText}
            searchText={searchText}
            renderBody={renderBody}
            renderAfter={renderAfter}
            reveal={columnReveal}
            scrollRef={scrollRef}
            wide={wide}
            onWideChange={setWide}
            followSeq={followSeq}
            paddingBottom={dock.paddingBottom}
            onColumnChange={setColumn}
          />
        </TurnEditsPaused.Provider>
        {loadFailure && (
          <div className="absolute inset-0 flex items-center justify-center px-4">
            {/* A card of its own: the text is too faint on the ocean backdrop */}
            <div className="rounded-xl border border-divider bg-surface-elevated px-6">
              <LoadFailure message={<span className="text-ink-muted">{loadFailure.message}</span>} onRetry={loadFailure.onRetry} />
            </div>
          </div>
        )}
        {/* A chat has no side question: comments only, kept with its draft */}
        {column && draftKey && (
          <Passages key={chatId} root={column} recipient={draftKey} read={readAnswerPassage} documentKey={REPLY.key} isPartial />
        )}
        <ComposerDock dock={dock} animate={launchedChatId === chatId}>
          <ChatInput
            ref={chatInputRef}
            chatId={chatId}
            draftKey={draftKey}
            onSend={handleSend}
            disabled={composerDisabled}
            extracting={extracting}
            isStreaming={isStreaming}
            onCancel={onCancel}
            slug={slug}
            context={context}
            attachMenuItems={attachMenuItems}
            leading={composerLeading}
            trailing={toolsMenu}
            complete={skills.complete}
            commandNames={skills.commandNames}
            hint={composerNotice}
          />
        </ComposerDock>
      </div>
      <AttachmentPreview
        attachment={previewAttachment}
        onClose={() => setPreviewTarget(null)}
        onContentChange={previewTarget && attachmentActions
          ? (newContent, base) => attachmentActions.onContentChange(previewTarget.messageIndex, previewTarget.name, newContent, base)
          : undefined}
      />
    </div>
  )
}
