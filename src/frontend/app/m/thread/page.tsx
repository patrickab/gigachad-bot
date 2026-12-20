// The phone's thread session `/m/thread?id=<thread id>` (contract mobile-ui): one agent thread in `ThreadConversation`,
// titled with the thread's title, back to the sessions list.
// - `useSearchParams` needs a Suspense boundary in the static export
"use client"

import { Suspense } from "react"
import { useSearchParams } from "next/navigation"
import { MobileScreen } from "@/features/mobile/MobileScreen"
import { SESSIONS_HREF } from "@/features/mobile/routes"
import { ThreadConversation } from "@/features/mobile/thread/ThreadConversation"
import { useThreadSelector } from "@/features/threads/useThread"
import type { LiveThreadState } from "@/lib/client"

const DEFAULT_TITLE = "Thread"

const selectTitle = (state: LiveThreadState) => state.summary?.title ?? null

function ThreadScreen({ threadId }: { threadId: string }) {
  const title = useThreadSelector(threadId, selectTitle)
  return (
    <MobileScreen title={title || DEFAULT_TITLE} back={SESSIONS_HREF}>
      <ThreadConversation threadId={threadId} />
    </MobileScreen>
  )
}

function ThreadPageBody() {
  const threadId = useSearchParams().get("id")
  if (!threadId) {
    return (
      <MobileScreen title={DEFAULT_TITLE} back={SESSIONS_HREF}>
        <p className="px-3 py-3 text-sm text-ink-faint">No thread given</p>
      </MobileScreen>
    )
  }
  return <ThreadScreen threadId={threadId} />
}

export default function MobileThreadPage() {
  return (
    <Suspense>
      <ThreadPageBody />
    </Suspense>
  )
}
