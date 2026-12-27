// The factory's analytics with the waves of a thread to pick from.
"use client"

import { WaveAnalytics } from "@/features/factory/panel/WaveAnalytics"
import { useThreadWork } from "../useThreadWork"

function OfThread({ threadId }: { threadId: string }) {
  const { waves } = useThreadWork(threadId)
  return <WaveAnalytics waves={waves.map(({ id, tag }) => ({ id, tag }))} />
}

export function ThreadAnalytics({ threadId }: { threadId: string | null }) {
  return threadId === null ? <WaveAnalytics waves={[]} /> : <OfThread threadId={threadId} />
}
