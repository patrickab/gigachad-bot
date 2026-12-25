// A workbench's chat drawer: its thread (`useDocumentChat`, opened only while the drawer is open) and quotes into the composer draft.
// - The tab's item keeps the shown thread's id through `chatSessionId`, so a reload reopens the same thread
"use client"

import { useRef, useState } from "react"
import { createPortal } from "react-dom"
import { ErrorText } from "@/components/ui/ErrorText"
import { useTopBarSlot } from "@/components/ui/top-bar/TopBarSlots"
import { ThreadTab } from "@/features/pi/PiTab"
import type { PiInsertion } from "@/features/pi/PiComposer"
import type { PiCatalogProps } from "@/features/pi/PiTopBar"
import { DocumentChat, SessionMenu } from "./DocumentChat"
import { useFreePanelFront } from "@/features/editor/FilePanel"
import { useDocumentChat, type DocumentChat as DocumentChatState } from "@/hooks/useDocumentChat"

/** What a workbench's owner hands its chat: the thread the tab's item shows, the drawer, the composer's commands and the chats' model catalog. */
export interface WorkbenchChatProps {
  /** The thread this tab's item shows, undefined before the first one. */
  chatSessionId: string | undefined
  onChatSessionChange: (sessionId: string) => void
  drawerOpen: boolean
  onDrawerOpenChange: (open: boolean) => void
  modelProps: PiCatalogProps
}

/** One workbench's chat and the text waiting to go into its composer draft. */
export interface WorkbenchChatState {
  chat: DocumentChatState
  insertion: PiInsertion | null
  /** Put `text` into the composer draft, opening the drawer if it is closed or covered. */
  quote: (text: string) => void
  onInserted: () => void
}

/** Width of the chat panel (the tab's file panel card, like the PDF chat), the workbench's content shares what is left. */
const DRAWER_WIDTH_PX = 360

/** The chat linked to `key` (`useDocumentChat`), naming the file to a new thread with `lead(cwd)`, with quotes into its draft. It opens only once the drawer is open, so browsing files starts no thread. */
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
  return { chat, insertion, quote, onInserted: () => setInsertion(null) }
}

/** The chat drawer of a workbench in the tab's file panel. Its header holds the thread's model and thinking controls, a chat's dropdown and selector. */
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
    />
  )
}

/** The chat as the tab's main view while its document shows in a window or panel: laid out like an agent thread's tab, with the file's threads in the top bar. */
export function WorkbenchMainChat({ state, modelProps }: { state: WorkbenchChatState; modelProps: PiCatalogProps }) {
  const { chat, insertion, onInserted } = state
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
          repo={opened.cwd}
          slots={slots}
          modelProps={modelProps}
          openThread={chat.select}
          insertion={insertion}
          onInserted={onInserted}
          lead={chat.lead}
          onLeadSent={chat.onLeadSent}
        />
      ) : <div role="status" className="flex flex-1 items-center justify-center text-xs text-ink-faint">{error ? <ErrorText>{error}</ErrorText> : "Loading…"}</div>}
      {opened && error && <ErrorText className="px-4 pb-2 text-center">{error}</ErrorText>}
    </div>
  )
}
