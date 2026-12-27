// The tree of factory waves and their tasks: a container per track, milestone and wave.
// - A closed container draws its row alone; an open one reads what happened to the wave (`useWaveDetail`)
"use client"

import type { ReactNode } from "react"
import { CardMeta, Container } from "@/components/ui/ContainerCard"
import { ErrorText } from "@/components/ui/ErrorText"
import { waveStageLabel, type FactoryBoardWave, type FactoryTask, type FactoryUsage } from "@/lib/domain/factory"
import { formatFlow } from "./usage"
import { useWaveDetail } from "./useFactoryTasks"
import { SessionButton, WaveOutcome } from "./WaveOutcome"
import type { WaveGroup } from "./waveTree"

/** A container's meta line: its stage and spend. */
function ContainerMeta({ stage, usage }: { stage?: { label: string; failed: boolean }; usage: FactoryUsage | null }) {
  return <CardMeta stage={stage} trailing={usage && formatFlow(usage)} trailingLabel="Tokens and cost" />
}

/** What every container passes down: the done tasks per wave, how to draw one, how to open a Pi session. */
interface ContainerProps {
  /** A wave's done tasks, by wave id, in the order they show. */
  doneTasks: ReadonlyMap<string, readonly FactoryTask[]>
  renderTask: (task: FactoryTask) => ReactNode
  onOpenSession: (sessionId: string) => void
  /** Whether the containers start open: a finished wave's start closed. */
  defaultOpen: boolean
}

/** The outcome of an open wave; mounted only while its container is open, as mounting reads it. */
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

/**
 * One wave in its column: `done/total`, title, stage and spend, then while open its done tasks as cards and what
 * happened to it: the declaring supervisor's session, reviews, failed gates and merge.
 */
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

/** A track or milestone in a column: `merged/waves`, its name, summed spend. */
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

/**
 * The waves of one column in their containers: a container per prefix of their tags (track, milestone) wrapping one
 * per wave. A wave with a one-segment tag has no outer container, nor has a wave alone in its group.
 */
export function WaveContainers({ group, ...props }: ContainerProps & { group: WaveGroup }) {
  return (
    <>
      {group.children.map((child) => {
        // A group holding only one wave adds a frame around it and nothing else: draw the wave itself.
        const only = child.children.length === 0 && child.waves.length === 1 ? child.waves[0] : null
        return only ? <WaveContainer key={child.path} wave={only} {...props} /> : <GroupContainer key={child.path} group={child} {...props} />
      })}
      {group.waves.map((wave) => <WaveContainer key={wave.id} wave={wave} {...props} />)}
    </>
  )
}
