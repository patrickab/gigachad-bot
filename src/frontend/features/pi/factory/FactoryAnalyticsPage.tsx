// The factory's analytics, with the waves of the session in front to pick from.
"use client"

import { LIBRARY_CLASS, LibraryPageHead } from "@/components/ui/Library"
import { WaveAnalytics } from "@/features/factory/panel/WaveAnalytics"
import { useStore } from "@/hooks/useStore"
import { cn } from "@/lib/utils"
import { frontThread } from "../frontThread"
import { useThreadWork } from "@/features/threads/useThreadWork"

function OfThread({ threadId }: { threadId: string }) {
  const { waves } = useThreadWork(threadId)
  return <WaveAnalytics waves={waves.map(({ id, tag }) => ({ id, tag }))} />
}

export function FactoryAnalyticsPage() {
  const threadId = useStore(frontThread, (thread) => thread?.threadId ?? null)
  return (
    <div className={cn(LIBRARY_CLASS, "h-full flex-col")}>
      <LibraryPageHead place="All sessions" />
      <div className="min-h-0 flex-1 overflow-y-auto px-4 pb-4 scrollbar-thin">
        {threadId === null ? <WaveAnalytics waves={[]} /> : <OfThread key={threadId} threadId={threadId} />}
      </div>
    </div>
  )
}
