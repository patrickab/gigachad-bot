// The Factory view of a phone thread: the waves its agent supervises and the agents at work for it.
"use client"

import { StatusDot } from "@/components/ui/StatusDot"
import { ErrorText } from "@/components/ui/ErrorText"
import type { ThreadWork } from "@/features/threads/useThreadWork"
import { isWaveFinal } from "@/features/factory/states"
import { WaveRow } from "../factory/FactoryRows"
import { EmptyNote, SectionHeading } from "../ui"

export function ThreadFactory({ work }: { work: ThreadWork }) {
  const { waves, activeAgents, error } = work
  const open = waves.filter((wave) => !isWaveFinal(wave))
  const finished = waves.filter(isWaveFinal)
  if (waves.length + activeAgents.length === 0) return error ? <ErrorText className="px-4 py-3">{error}</ErrorText> : <EmptyNote>This session has no factory work</EmptyNote>
  return (
    <div className="pb-6">
      <ErrorText className="px-4 py-2">{error}</ErrorText>
      {activeAgents.length > 0 && <>
        <SectionHeading count={activeAgents.length}>At work</SectionHeading>
        {activeAgents.map((agent) => (
          <div key={agent.id} className="flex min-h-12 items-center gap-3 px-4 py-2">
            <StatusDot tone="active" />
            <span className="min-w-0 flex-1"><span className="block truncate text-sm text-ink">{agent.name}</span><span className="block truncate text-xs text-ink-faint">{agent.description}</span></span>
          </div>
        ))}
      </>}
      {open.length > 0 && <><SectionHeading count={open.length}>Waves</SectionHeading>{open.map((wave) => <WaveRow key={wave.id} wave={wave} />)}</>}
      {finished.length > 0 && <><SectionHeading count={finished.length}>Finished</SectionHeading>{finished.map((wave) => <WaveRow key={wave.id} wave={wave} />)}</>}
    </div>
  )
}
