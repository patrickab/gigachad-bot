// A workbench's chat drawer: its thread (`useDocumentChat`, opened only while the drawer is open) and quotes into the composer draft.
// - The tab's item keeps the shown thread's id through `chatSessionId`, so a reload reopens the same thread
"use client"

import { useRef, useState } from "react"
import type { PiInsertion } from "@/features/pi/PiComposer"
import type { PiCatalogProps } from "@/features/pi/PiTopBar"
import { DocumentChat } from "./DocumentChat"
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
  /** Put `text` into the composer draft, opening the drawer if it is closed. */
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
  const quote = (text: string) => {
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
