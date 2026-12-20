// The phone's chat session `/m/chat?file=<history file>` (contract mobile-ui): one saved chat in `ChatConversation`,
// titled with the chat's title, back to the sessions list.
// - `useSearchParams` needs a Suspense boundary in the static export
"use client"

import { Suspense } from "react"
import { useSearchParams } from "next/navigation"
import { ChatConversation } from "@/features/mobile/chat/ChatConversation"
import { useChatSession } from "@/features/mobile/chat/useChatSession"
import { MobileScreen } from "@/features/mobile/MobileScreen"
import { SESSIONS_HREF } from "@/features/mobile/routes"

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
        <p className="px-3 py-3 text-sm text-ink-faint">No chat given</p>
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
