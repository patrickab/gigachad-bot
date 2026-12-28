// A workbench's chat: its thread, quotes into the composer draft, and the chat as drawer or as the tab's main view.
"use client"

import { useEffect, useEffectEvent, useRef, useState } from "react"
import { createPortal } from "react-dom"
import { ErrorText } from "@/components/ui/ErrorText"
import { useTopBarSlot } from "@/components/ui/top-bar/TopBarSlots"
import { ThreadTab } from "@/features/pi/PiTab"
import { useOutgoing, type OutgoingText } from "@/hooks/useOutgoing"
import { owedLeads } from "@/lib/workbenchLead"
import type { PiInsertion } from "@/features/pi/PiComposer"
import type { PiCatalogProps } from "@/features/pi/PiTopBar"
import { DocumentChat, SessionMenu } from "./DocumentChat"
import { useFreePanelFront } from "@/features/editor/FilePanel"
import { openChatOn, useDocumentChat, type DocumentChat as DocumentChatState } from "@/hooks/useDocumentChat"

export interface WorkbenchChatProps {
  /** The thread this tab's item shows, undefined before the first one. */
  chatSessionId: string | undefined
  onChatSessionChange: (sessionId: string) => void
  /** The agent thread the document was opened from: its chat until the item shows another. */
  originThread?: string
  drawerOpen: boolean
  onDrawerOpenChange: (open: boolean) => void
  modelProps: PiCatalogProps
}

export interface WorkbenchChatState {
  chat: DocumentChatState
  insertion: PiInsertion | null
  /** Put `text` into the composer draft, opening the drawer if it is closed or covered. */
  quote: (text: string) => void
  onInserted: () => void
  outgoing: OutgoingText | null
  /** Send `text` to the shown thread, opening the drawer. Answers whether the thread took it; the chat shows why not. */
  submit: (text: string) => Promise<boolean>
  /** The shown thread, opened when there is none yet. */
  threadId: () => Promise<string>
}

const DRAWER_WIDTH_PX = 360

/** The chat linked to `key`, a new thread gets `lead(cwd)`. It opens only once the drawer is open, so browsing starts no thread. */
export function useWorkbenchChat(key: string, lead: (cwd: string) => string, { chatSessionId, onChatSessionChange, drawerOpen, onDrawerOpenChange }: WorkbenchChatProps): WorkbenchChatState {
  const chat = useDocumentChat(key, lead, { sessionId: chatSessionId, onSessionChange: onChatSessionChange }, drawerOpen)
  const [insertion, setInsertion] = useState<PiInsertion | null>(null)
  const insertionCount = useRef(0)
  const freePanelFront = useFreePanelFront()
  const quote = (text: string) => {
    freePanelFront()
    onDrawerOpenChange(true)
    setInsertion({ id: ++insertionCount.current, text })
  }
  const failure = chat.opened === null || chat.isSwitching ? chat.error : null
  const { outgoing, submit } = useOutgoing({
    isOpen: drawerOpen,
    open: () => {
      freePanelFront()
      onDrawerOpenChange(true)
      if (failure !== null) chat.retry()
    },
    failure,
  })
  const threadId = async () => (chat.isSwitching ? undefined : chat.opened?.thread.threadId) ?? (await openChatOn(key, chatSessionId)).thread.threadId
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
  return { chat, insertion, quote, onInserted: () => setInsertion(null), outgoing: chat.isSwitching ? null : outgoing, submit, threadId }
}

export function WorkbenchChat({ state, drawerOpen, onDrawerOpenChange, modelProps }: Pick<WorkbenchChatProps, "drawerOpen" | "onDrawerOpenChange" | "modelProps"> & { state: WorkbenchChatState }) {
  if (!drawerOpen) return null
  return (
    <DocumentChat
      chat={state.chat}
      width={DRAWER_WIDTH_PX}
      onClose={() => onDrawerOpenChange(false)}
      modelProps={modelProps}
      insertion={state.insertion}
      onInserted={state.onInserted}
      outgoing={state.outgoing}
    />
  )
}

/** The chat as the tab's main view while its document shows in a window or panel. */
export function WorkbenchMainChat({ state, modelProps }: { state: WorkbenchChatState; modelProps: PiCatalogProps }) {
  const { chat, insertion, onInserted, outgoing } = state
  const { opened, error, pending } = chat
  const slots = { thinking: useTopBarSlot("reasoning"), model: useTopBarSlot("model"), usage: useTopBarSlot("usage") }
  const sessions = useTopBarSlot("sessions")
  return (
    <div className="flex h-full min-h-0 min-w-0 flex-1 flex-col">
      {sessions && createPortal(<SessionMenu chat={chat} onNew={() => chat.reset(opened?.thread.model ?? null)} />, sessions)}
      {opened && !pending ? (
        <ThreadTab
          key={opened.thread.threadId}
          threadId={opened.thread.threadId}
          repo={opened.thread.cwd}
          slots={slots}
          modelProps={modelProps}
          openThread={chat.select}
          insertion={insertion}
          onInserted={onInserted}
          outgoing={outgoing}
          lead={chat.lead}
          onLeadSent={chat.onLeadSent}
        />
      ) : <div role="status" className="flex flex-1 items-center justify-center text-xs text-ink-faint">{error ? <ErrorText>{error}</ErrorText> : "Loading…"}</div>}
      {opened && error && <ErrorText className="px-4 pb-2 text-center">{error}</ErrorText>}
    </div>
  )
}
