// A workbench's chat: its thread, quotes into the composer draft, and the chat in each of its places.
"use client"

import { useEffect, useEffectEvent, useRef, useState, useSyncExternalStore } from "react"
import { createPortal } from "react-dom"
import { ErrorText } from "@/components/ui/ErrorText"
import { useTopBarSlot } from "@/components/ui/top-bar/TopBarSlots"
import { ThreadTab } from "@/features/pi/PiTab"
import { useOutgoing, type OutgoingText } from "@/hooks/useOutgoing"
import { liveThread, markWorkbenchChatInformed } from "@/lib/client"
import { dirName } from "@/lib/paths"
import { owedLeads } from "@/lib/workbenchLead"
import type { PiInsertion } from "@/features/pi/PiComposer"
import type { PiCatalogProps } from "@/features/pi/PiTopBar"
import { revealed, type WorkbenchPlaces } from "./arrangement"
import { SessionMenu, SidebarDocumentChat, threadOf } from "./DocumentChat"
import { EditorNote } from "./WorkbenchFrame"
import { openChatOn, useDocumentChat, type DocumentChat as DocumentChatState } from "@/hooks/useDocumentChat"

export interface WorkbenchChatProps {
  /** The thread this tab's item shows, undefined before the first one. */
  chatSessionId: string | undefined
  onChatSessionChange: (sessionId: string) => void
  /** The agent thread the document was opened from: shown until the item has a chat, and attached to the document by the first message from here. */
  originThread?: string
  places: WorkbenchPlaces
  modelProps: PiCatalogProps
}

/** A thread as a workbench shows it, and the lines its next message starts with. */
export interface ShownThread {
  threadId: string
  cwd: string
  lead: string | undefined
  onLeadSent: () => void
}

export interface WorkbenchChatState {
  chat: DocumentChatState
  /** An agent's thread the document is not attached to, shown while `chat` has none open. */
  visited: ShownThread | null
  insertion: PiInsertion | null
  /** Put `text` into the composer draft, showing the chat. */
  quote: (text: string) => void
  onInserted: () => void
  outgoing: OutgoingText | null
  /** Send `text` to the shown thread, showing the chat. Answers whether the thread took it; the chat shows why not. */
  submit: (text: string) => Promise<boolean>
  /** The shown thread, opened when there is none yet. */
  threadId: () => Promise<string>
}

const subscribeToNothing = () => () => {}

/** Whether `threadId` was found to be deleted. Remembered, since a thread nobody shows any more forgets it. */
function useIsThreadMissing(threadId: string | undefined): boolean {
  const live = threadId === undefined ? null : liveThread(threadId)
  const read = () => live?.store.get().isMissing ?? false
  const isMissing = useSyncExternalStore(live?.store.subscribe ?? subscribeToNothing, read, read)
  const [missing, setMissing] = useState<string | null>(null)
  if (threadId !== undefined && isMissing && missing !== threadId) setMissing(threadId)
  return threadId !== undefined && (isMissing || missing === threadId)
}

/** Make `threadId` the chat of the document `key`, which its message just named. Answers the thread the document got. */
async function attachThread(key: string, threadId: string): Promise<string> {
  const { thread } = await openChatOn(key, threadId)
  await markWorkbenchChatInformed(key, thread.threadId)
  return thread.threadId
}

/**
 * The agent thread a document was opened from, until the item has a chat of its own. Looking at a document must not make it the thread's:
 * only a message sent from here attaches it, led by `lead(cwd)`.
 */
function useVisitedThread(key: string, lead: (cwd: string) => string, { originThread, chatSessionId, onChatSessionChange }: Pick<WorkbenchChatProps, "originThread" | "chatSessionId" | "onChatSessionChange">, isChatOpen: boolean): ShownThread | null {
  const [attached, setAttached] = useState<{ key: string; threadId: string } | null>(null)
  const isAttached = attached !== null && attached.key === key && attached.threadId === originThread
  const isVisited = originThread !== undefined && !isChatOpen && (chatSessionId === undefined || (isAttached && chatSessionId === originThread))
  const live = isVisited ? liveThread(originThread) : null
  useEffect(() => live?.attach(), [live])
  const readCwd = () => live?.store.get().summary?.cwd ?? null
  const cwd = useSyncExternalStore(live?.store.subscribe ?? subscribeToNothing, readCwd, readCwd)

  const onAttached = useEffectEvent(onChatSessionChange)
  const attaching = isAttached && chatSessionId === undefined ? originThread : undefined
  useEffect(() => {
    if (attaching === undefined) return
    // The item of a document that was closed or left meanwhile must not come back
    let isLeft = false
    attachThread(key, attaching).then(
      (threadId) => { if (!isLeft) onAttached(threadId) },
      // The message itself went out. The next one names the document again and tries anew
      () => { if (!isLeft) setAttached(null) },
    )
    return () => { isLeft = true }
  }, [key, attaching])

  if (!isVisited) return null
  return {
    threadId: originThread,
    cwd: cwd ?? dirName(key),
    lead: cwd === null || isAttached ? undefined : lead(cwd),
    onLeadSent: () => setAttached({ key, threadId: originThread }),
  }
}

/** The chat linked to `key`, a new thread gets `lead(cwd)`. */
export function useWorkbenchChat(key: string, lead: (cwd: string) => string, { chatSessionId, onChatSessionChange, originThread: openedFrom, places }: WorkbenchChatProps): WorkbenchChatState {
  // Without its agent thread the document has the chat of any other file
  const isOriginMissing = useIsThreadMissing(chatSessionId === undefined ? openedFrom : undefined)
  const originThread = isOriginMissing ? undefined : openedFrom
  const showChat = () => places.arrange((from) => revealed("chat", from))
  const isOnlyVisiting = chatSessionId === undefined && originThread !== undefined
  const chat = useDocumentChat(key, lead, { sessionId: chatSessionId, onSessionChange: onChatSessionChange }, !isOnlyVisiting)
  const visited = useVisitedThread(key, lead, { originThread, chatSessionId, onChatSessionChange }, chat.opened !== null)
  const [insertion, setInsertion] = useState<PiInsertion | null>(null)
  const insertionCount = useRef(0)
  const quote = (text: string) => {
    showChat()
    setInsertion({ id: ++insertionCount.current, text })
  }
  const failure = visited === null && (chat.opened === null || chat.isSwitching) ? chat.error : null
  const { outgoing, submit } = useOutgoing({
    isOpen: true,
    open: () => {
      showChat()
      if (failure !== null) chat.retry()
    },
    failure,
  })
  const threadId = async () => visited?.threadId ?? (chat.isSwitching ? undefined : chat.opened?.thread.threadId) ?? (await openChatOn(key, chatSessionId)).thread.threadId
  // The thread's own tab sends it too, whichever message goes out first
  const owedTo = chat.opened?.thread.threadId
  const owed = chat.lead
  const onLeadSent = useEffectEvent(chat.onLeadSent)
  useEffect(() => {
    if (owedTo === undefined || owed === undefined) return
    const offer = { threadId: owedTo, lead: owed, onSent: () => onLeadSent() }
    owedLeads.set([...owedLeads.get(), offer])
    return () => owedLeads.set(owedLeads.get().filter((other) => other !== offer))
  }, [owedTo, owed])
  return { chat, visited, insertion, quote, onInserted: () => setInsertion(null), outgoing: chat.isSwitching ? null : outgoing, submit, threadId }
}

export type ChatPlace = "left" | "center"

/** The chat in its place: the tab's main view or the left sidebar. */
export function WorkbenchChat({ state, place, modelProps }: Pick<WorkbenchChatProps, "modelProps"> & { state: WorkbenchChatState; place: ChatPlace }) {
  if (place === "center") return <WorkbenchMainChat state={state} modelProps={modelProps} />
  const { chat, visited, insertion, onInserted, outgoing } = state
  return <SidebarDocumentChat {...{ chat, visited, modelProps, insertion, onInserted, outgoing }} />
}

function WorkbenchMainChat({ state, modelProps }: { state: WorkbenchChatState; modelProps: PiCatalogProps }) {
  const { chat, visited, insertion, onInserted, outgoing } = state
  const { opened, error } = chat
  const thread = visited ?? threadOf(chat)
  const slots = { thinking: useTopBarSlot("reasoning"), model: useTopBarSlot("model"), usage: useTopBarSlot("usage") }
  const sessions = useTopBarSlot("sessions")
  return (
    <div className="flex h-full min-h-0 min-w-0 flex-1 flex-col">
      {sessions && createPortal(<SessionMenu chat={chat} onNew={() => chat.reset(opened?.thread.model ?? null)} />, sessions)}
      {thread ? (
        <ThreadTab
          key={thread.threadId}
          threadId={thread.threadId}
          repo={thread.cwd}
          slots={slots}
          modelProps={modelProps}
          openThread={chat.select}
          insertion={insertion}
          onInserted={onInserted}
          outgoing={outgoing}
          lead={thread.lead}
          onLeadSent={thread.onLeadSent}
        />
      ) : <EditorNote role="status">{error ? <ErrorText>{error}</ErrorText> : "Loading…"}</EditorNote>}
      {opened && error && <ErrorText className="px-4 pb-2 text-center">{error}</ErrorText>}
    </div>
  )
}
