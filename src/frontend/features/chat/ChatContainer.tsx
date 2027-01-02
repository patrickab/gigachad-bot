// The chat view: the question-answer pairs, the floating composer and the attachment preview.
"use client"

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { loadMarkdownRenderer } from "@/components/content/markdown/loadRenderer"
import { Passages } from "@/components/content/passages/Passages"
import type { Message, Attachment } from "@/lib/domain/types"
import { LoadFailure } from "@/components/ui/DocumentLoadState"
import { ChatInput, type AttachMenuItem, type ChatContext, type ChatInputHandle, type ComposerMessage, type SendAnswer } from "@/features/conversation/composer/ChatInput"
import { AttachmentPreview } from "@/features/conversation/preview/AttachmentPreview"
import { isImageAttachment } from "@/features/conversation/attachments"
import { GitFork } from "lucide-react"
import { REPLY, readAnswerPassage } from "@/features/conversation/answerPassage"
import { ConversationColumn, scrollToTurn, type ConversationReveal, type ConversationTurn } from "@/features/conversation/ConversationColumn"
import { useSearchHitsBar } from "@/features/conversation/searchHits"
import { currentRange, scrollToRange, useTextHighlights, type TextHighlight, type TextMatcher } from "@/features/conversation/useTextHighlights"
import { TurnEditsPaused } from "@/features/conversation/TurnQuestion"
import { useConversationRecording, useSendWatch } from "@/features/conversation/useConversationRecording"
import { useTabActive } from "@/contexts/TabContext"
import { answerText, untaggedAnswer } from "@/lib/answerSegments"
import { ChatPairBody, chatPairPreview, pairLabel } from "./ChatPair"
import { findAttachment } from "@/features/chat/attachments"
import { keyPairs, pairMessages, type Pair } from "@/lib/domain/pairs"
import { cancelInteraction, interactionPainted, startInteraction } from "@/lib/perf"
import { ComposerDock, useComposerDock } from "@/features/conversation/ComposerDock"
import { ToolsMenu } from "./ToolsMenu"
import { useChatSkills } from "./useChatSkills"

/** The `ordinal`-th match of `query` in a pair's question or answer, as the chat search counts it. */
export interface ChatRevealHit {
  query: string
  role: "user" | "assistant"
  ordinal: number
}

/**
 * Asks the chat of `historyFile` to scroll to a pair; a new `seq` asks again.
 * With a `hit` it scrolls to the match, paints the query's matches and offers to step through them, until cleared,
 * a reveal without one, or another chat.
 */
export interface ChatReveal {
  historyFile: string | null
  qaIndex: number | null
  hit?: ChatRevealHit | null
  seq: number
}

// Matches like the chat search: the query verbatim, case-insensitive
const chatMatcher: TextMatcher = (query) => {
  if (!query) return null
  const pattern = new RegExp(query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi")
  return (text) => [...text.matchAll(pattern)].map((match) => ({ start: match.index, end: match.index + match[0].length }))
}

const chatTextId = (globalIndex: number, role: ChatRevealHit["role"]) => `${globalIndex}:${role}`

function chatHighlight(hit: ChatRevealHit, globalIndex: number): TextHighlight {
  return { name: "chat-search", query: hit.query, matcher: chatMatcher, attribute: "data-chat-text", current: { value: chatTextId(globalIndex, hit.role), ordinal: hit.ordinal } }
}

/** What the chat has revealed: the turn `key`, and the match in it when a search asked. */
interface RevealedTurn {
  key: string
  hit: ChatRevealHit | null
}

interface ChatMatch {
  key: string
  role: ChatRevealHit["role"]
  ordinal: number
}

/** Every match of `query` in the chat, in reading order. */
function chatMatches(turns: readonly ChatTurn[], query: string): ChatMatch[] {
  const find = chatMatcher(query)
  if (!find) return []
  return turns.flatMap(({ key, pair }) => {
    const texts = [["user", pair.user.content], ["assistant", untaggedAnswer(pair.assistant.content)]] as const
    return texts.flatMap(([role, text]) => find(text).map((_, ordinal) => ({ key, role, ordinal })))
  })
}

export interface AttachmentActions {
  onToggleActive: (messageIndex: number, attachmentName: string) => void
  onRemove: (messageIndex: number, attachmentName: string) => void
  onContentChange: (messageIndex: number, attachmentName: string, newContent: string, base?: string) => void | Promise<string | void>
  /** Re-read the reference `path`, so its preview shows the file as it is now. */
  onPreviewOpen: (path: string) => Promise<void>
}

export interface ChatContainerProps {
  chatId: string
  /** Conversation the composer keeps its unsent text for. */
  draftKey?: string | null
  /** The saved history shown, null for an unsaved chat: only a reveal for it applies here. */
  historyFile?: string | null
  messages: Message[]
  /** The chat's saved history has not arrived, also after a failed load: no empty state, and nothing is sent. */
  historyLoading?: boolean
  loadFailure?: { message: string; onRetry: () => void } | null
  isStreaming: boolean
  /** False refuses the message: the composer keeps it. A rejection gives it back to the composer later. */
  onSend: (text: string, attachments: Attachment[]) => void | false | Promise<void>
  onCancel: () => void
  /** Replace the pair whose question is at message `index`, and every later one, by the edited `text`. Unset -> no edit. */
  onEditPair?: (index: number, text: string) => void
  onBranch?: (qaIndex: number) => void
  reveal?: ChatReveal
  branchMessageIdx?: number | null
  slug?: string | null
  extracting?: boolean
  chatInputRef?: React.RefObject<ChatInputHandle | null>
  attachmentActions?: AttachmentActions
  attachMenuItems?: AttachMenuItem[]
  composerLeading?: ReactNode
  composerNotice?: string
}

interface ChatTurn extends ConversationTurn {
  pair: Pair
}

/** Keys of `pairs` that survive the delete of an earlier pair. */
function usePairKeys(pairs: Pair[]): string[] {
  const [state, setState] = useState(() => ({ pairs, ...keyPairs(pairs) }))
  if (state.pairs === pairs) return state.keys
  const next = { pairs, ...keyPairs(pairs, state) }
  setState(next)
  return next.keys
}

/** The previous list while `entries` holds the same attachments at the same messages, so a streamed frame skips the composer. */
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
  const isEmpty = messages.length === 0 && !historyLoading
  useEffect(() => { if (!isEmpty) loadMarkdownRenderer() }, [isEmpty])

  // Only a first message sent here animates the composer to the bottom, a loading history jumps
  const [launchedChatId, setLaunchedChatId] = useState<string | null>(null)
  const [previewTarget, setPreviewTarget] = useState<{ messageIndex: number; name: string } | null>(null)
  const previewAttachment = previewTarget ? findAttachment(messages[previewTarget.messageIndex], previewTarget.name) ?? null : null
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
    hasOutput: hasModelOutput(messages.at(-1)),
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
  // A reveal is settled once, when its own chat has loaded, so it never waits for later messages
  // `jump` is new for every reveal and step, so the column scrolls once for each
  const [settled, setSettled] = useState<{ seq: number | null; historyFile: string | null; jump: number; revealed: RevealedTurn | null }>({ seq: null, historyFile, jump: 0, revealed: null })
  if (settled.historyFile !== historyFile) {
    setSettled({ ...settled, historyFile, revealed: null })
  } else if (reveal && historyFile !== null && reveal.historyFile === historyFile && reveal.seq !== settled.seq && !historyLoading) {
    const key = reveal.qaIndex === null ? undefined : turns[reveal.qaIndex]?.key
    setSettled({ seq: reveal.seq, historyFile, jump: settled.jump + 1, revealed: key === undefined ? null : { key, hit: reveal.hit ?? null } })
  }
  const revealed = settled.historyFile === historyFile ? settled.revealed : null
  const hit = revealed?.hit ?? null
  const revealedTurn = turns.find((turn) => turn.key === revealed?.key)
  const highlight = hit && revealedTurn ? chatHighlight(hit, revealedTurn.pair.globalIndex) : null
  const columnReveal: ConversationReveal | null = revealed && {
    key: revealed.key,
    seq: settled.jump,
    scroll: highlight ? (root) => {
      const range = currentRange(root, highlight)
      if (!range) return scrollToTurn(root, revealed.key)
      scrollToRange(root, range)
      return true
    } : undefined,
  }
  const revealedTextId = highlight?.current?.value
  const scrollRef = useRef<HTMLDivElement>(null)
  useTextHighlights(scrollRef, highlight)

  const query = hit?.query
  const matches = useMemo(() => (query === undefined ? [] : chatMatches(turns, query)), [turns, query])
  const matchIndex = matches.findIndex((match) => match.key === revealed?.key && match.role === hit?.role && match.ordinal === hit.ordinal)
  const stepHit = useCallback((delta: 1 | -1) => {
    if (query === undefined || matches.length === 0) return
    // From a hit that is not among the matches, back means the last one
    const from = matchIndex < 0 && delta < 0 ? 0 : matchIndex
    const { key, role, ordinal } = matches[(from + delta + matches.length) % matches.length]
    setSettled((previous) => ({ ...previous, jump: previous.jump + 1, revealed: { key, hit: { query, role, ordinal } } }))
  }, [query, matches, matchIndex])
  const clearHit = useCallback(() => setSettled((previous) => ({ ...previous, revealed: null })), [])
  const searchHitsBar = useSearchHitsBar({
    index: matchIndex < 0 ? null : matchIndex,
    count: hit ? matches.length : undefined,
    onStep: stepHit,
    onClear: clearHit,
    transcriptRef: scrollRef,
  })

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
  const handleSend = useCallback(({ text, attachments }: ComposerMessage): SendAnswer => {
    if (historyLoading) return { outcome: "refused" }
    startInteraction("send")
    sendWatch.start()
    const sending = onSend(text, attachments)
    if (sending === false) {
      sendWatch.end()
      return { outcome: "refused" }
    }
    setFollowSeq((seq) => seq + 1)
    if (messages.length === 0) setLaunchedChatId(chatId)
    return { outcome: Promise.resolve(sending).then(() => "sent") }
  }, [historyLoading, onSend, messages.length, chatId, sendWatch])

  // Not while `extracting`, which blocks the send by itself: a disabled editor would lose the focus on every send
  const composerDisabled = isStreaming || historyLoading
  // The composer is memoized
  const toolsMenu = useMemo(() => <ToolsMenu disabled={composerDisabled} />, [composerDisabled])

  // An open preview of a removed message closes with it
  const handleEdit = useMemo(() => onEditPair && ((index: number, text: string) => {
    setPreviewTarget((target) => (target && target.messageIndex >= index ? null : target))
    setFollowSeq((seq) => seq + 1)
    onEditPair(index, text)
  }), [onEditPair])

  const attachments = useKeptWhileSame(messages.flatMap((m, messageIndex) => (m.attachments ?? []).map((attachment) => ({ messageIndex, attachment }))))
  const imageBrowsing = previewTarget ? {
    images: attachments.map(({ attachment }) => attachment).filter(isImageAttachment),
    onSelect: (image: Attachment) => {
      const owner = attachments.find(({ attachment }) => attachment === image)
      if (owner) setPreviewTarget({ messageIndex: owner.messageIndex, name: image.name })
    },
  } : undefined
  const context = useMemo<ChatContext | undefined>(
    () => attachmentActions && {
      attachments,
      onToggleActive: attachmentActions.onToggleActive,
      onRemove: attachmentActions.onRemove,
      onOpen: (messageIndex, attachment) => void openPreview(messageIndex, attachment),
    },
    [attachmentActions, attachments, openPreview],
  )

  // Settled pairs must get equal props on every streamed frame, else the whole conversation re-renders per token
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
        <TurnEditsPaused.Provider value={isStreaming || Boolean(extracting)}>
          <ConversationColumn
            key={chatId}
            turns={turns}
            renderPreview={renderPreview}
            previewText={previewText}
            searchText={searchText}
            renderBody={renderBody}
            renderAfter={renderAfter}
            header={searchHitsBar}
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
        browsing={imageBrowsing}
        onClose={() => setPreviewTarget(null)}
        onContentChange={previewTarget && attachmentActions
          ? (newContent, base) => attachmentActions.onContentChange(previewTarget.messageIndex, previewTarget.name, newContent, base)
          : undefined}
      />
    </div>
  )
}
