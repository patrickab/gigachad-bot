// The phone's page of one saved chat, `/m/chat?file=<history file>`.
"use client"

import { Suspense } from "react"
import { useSearchParams } from "next/navigation"
import { ChatConversation } from "@/features/mobile/chat/ChatConversation"
import { useChatSession } from "@/features/mobile/chat/useChatSession"
import { MobileScreen } from "@/features/mobile/MobileScreen"
import { SESSIONS_HREF } from "@/features/mobile/routes"
import { AlertNote } from "@/features/mobile/ui"

const DEFAULT_TITLE = "Chat"

function ChatScreen({ historyFile }: { historyFile: string }) {
  const session = useChatSession(historyFile)
  return (
    <MobileScreen title={session.chat?.title || DEFAULT_TITLE} back={SESSIONS_HREF}>
      <ChatConversation session={session} />
    </MobileScreen>
  )
}

function ChatPageBody() {
  const historyFile = useSearchParams().get("file")
  if (!historyFile) {
    return (
      <MobileScreen title={DEFAULT_TITLE} back={SESSIONS_HREF}>
        <AlertNote>No chat given</AlertNote>
      </MobileScreen>
    )
  }
  return <ChatScreen key={historyFile} historyFile={historyFile} />
}

export default function MobileChatPage() {
  return (
    <Suspense>
      <ChatPageBody />
    </Suspense>
  )
}
