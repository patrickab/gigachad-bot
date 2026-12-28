// The tree of factory waves and their tasks: a container per track, milestone and wave.
"use client"

import type { ReactNode } from "react"
import { CardMeta, Container } from "@/components/ui/ContainerCard"
import { ErrorText } from "@/components/ui/ErrorText"
import { waveStageLabel, type FactoryBoardWave, type FactoryTask, type FactoryUsage } from "@/lib/domain/factory"
import { formatFlow } from "./usage"
import { useWaveDetail } from "./useFactoryTasks"
import { SessionButton, WaveOutcome } from "./WaveOutcome"
import type { WaveGroup } from "./waveTree"

function ContainerMeta({ stage, usage }: { stage?: { label: string; failed: boolean }; usage: FactoryUsage | null }) {
  return <CardMeta stage={stage} trailing={usage && formatFlow(usage)} trailingLabel="Tokens and cost" />
}

interface ContainerProps {
  /** By wave id, in the order they show. */
  doneTasks: ReadonlyMap<string, readonly FactoryTask[]>
  renderTask: (task: FactoryTask) => ReactNode
  onOpenSession: (sessionId: string) => void
  defaultOpen: boolean
}

/** Mounting reads the wave's detail: mount it only in an open container. */
function OpenedWaveOutcome({ wave, onOpenSession }: { wave: FactoryBoardWave; onOpenSession: (sessionId: string) => void }) {
  const { detail, error } = useWaveDetail(wave.id, wave)
  return (
    <>
      <ErrorText className="text-[11px]">{error}</ErrorText>
      {detail ? <WaveOutcome wave={detail} onOpenSession={onOpenSession} />
        : !error && <span role="status" className="text-[11px] text-ink-faint">Loading…</span>}
    </>
  )
}

/** One wave with its done tasks and, while open, what happened to it. */
function WaveContainer({ wave, doneTasks, renderTask, onOpenSession, defaultOpen }: ContainerProps & { wave: FactoryBoardWave }) {
  const done = doneTasks.get(wave.id) ?? []
  const stage = { label: waveStageLabel(wave), failed: wave.interrupted || wave.stage === "blocked" }
  return (
    <Container
      label={wave.title}
      defaultOpen={defaultOpen}
      count={`${wave.counts.done}/${wave.counts.total}`}
      description={null}
      meta={<ContainerMeta stage={stage} usage={wave.usage} />}
    >
      {done.map((task) => <div key={task.id}>{renderTask(task)}</div>)}
      <div className="flex flex-col px-1">
        {wave.origin && (
          <div className="group flex items-baseline gap-2 text-[11px] text-ink-subtle">
            <span>supervisor</span>
            <SessionButton label="Open supervisor session" sessionId={wave.origin} onOpenSession={onOpenSession} />
          </div>
        )}
        <OpenedWaveOutcome wave={wave} onOpenSession={onOpenSession} />
      </div>
    </Container>
  )
}

/** A track or milestone, counting its merged waves. */
function GroupContainer({ group, ...props }: ContainerProps & { group: WaveGroup }) {
  return (
    <Container
      label={group.name}
      defaultOpen={props.defaultOpen}
      count={`${group.counts.merged}/${group.counts.total}`}
      description={null}
      meta={<ContainerMeta usage={group.usage} />}
    >
      <WaveContainers group={group} {...props} />
    </Container>
  )
}

/** The waves of `group` and the groups below it as containers. */
export function WaveContainers({ group, ...props }: ContainerProps & { group: WaveGroup }) {
  return (
    <>
      {group.children.map((child) => {
        // A group around a single wave would only add a frame
        const only = child.children.length === 0 && child.waves.length === 1 ? child.waves[0] : null
        return only ? <WaveContainer key={child.path} wave={only} {...props} /> : <GroupContainer key={child.path} group={child} {...props} />
      })}
      {group.waves.map((wave) => <WaveContainer key={wave.id} wave={wave} {...props} />)}
    </>
  )
}
