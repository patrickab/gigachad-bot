// The phone's thread session `/m/thread?id=<thread id>` (contract mobile-ui): one agent thread in `ThreadScreen`.
// - `useSearchParams` needs a Suspense boundary in the static export
"use client"

import { Suspense } from "react"
import { useSearchParams } from "next/navigation"
import { MobileScreen } from "@/features/mobile/MobileScreen"
import { SESSIONS_HREF } from "@/features/mobile/routes"
import { ThreadScreen } from "@/features/mobile/thread/ThreadScreen"
import { EmptyNote } from "@/features/mobile/ui"

function ThreadPageBody() {
  const threadId = useSearchParams().get("id")
  if (!threadId) return <MobileScreen title="Thread" back={SESSIONS_HREF}><EmptyNote>No thread given</EmptyNote></MobileScreen>
  return <ThreadScreen key={threadId} threadId={threadId} />
}

export default function MobileThreadPage() {
  return <Suspense><ThreadPageBody /></Suspense>
}
