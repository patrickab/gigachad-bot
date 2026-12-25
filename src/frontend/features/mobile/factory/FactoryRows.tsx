// The rows of the phone's factory: a wave with its progress and a task, each leading to its own screen. Used by the
// factory channel and by a thread's Factory view.
"use client"

import Link from "next/link"
import { StatusDot, type StatusTone } from "@/components/ui/StatusDot"
import { taskStatusLine, taskTone } from "@/features/factory/states"
import { waveName } from "@/features/factory/waveTree"
import { useNowMs } from "@/hooks/useNowMs"
import { waveStageLabel, type FactoryTask, type FactoryWave, type FactoryWaveRow } from "@/lib/domain/factory"
import { cn, compactElapsed } from "@/lib/utils"
import { taskHref, waveHref } from "../routes"

const ROW = "flex min-h-14 items-center gap-3 px-4 py-2 active:bg-hover"

export const isWaveFinal = (wave: Pick<FactoryWave, "stage">): boolean => wave.stage === "merged" || wave.stage === "cancelled"

export function waveTone(wave: FactoryWaveRow): StatusTone {
  if (wave.attention) return wave.interrupted || wave.stage === "blocked" ? "error" : "attention"
  if (wave.stage === "merged") return "done"
  if (!wave.running) return "idle"
  return wave.stage === "reviewing" || wave.stage === "merging" ? "landing" : "active"
}

export function WaveRow({ wave }: { wave: FactoryWaveRow }) {
  const { done, total } = wave.counts
  return (
    <Link href={waveHref(wave.repo, wave.id)} className={ROW}>
      <StatusDot tone={waveTone(wave)} />
      <span className="min-w-0 flex-1">
        <span className="block truncate text-sm text-ink">{wave.title}</span>
        <span className="block truncate text-xs text-ink-faint">{waveName(wave)} · {waveStageLabel(wave)}</span>
        {!isWaveFinal(wave) && total > 0 && (
          <span className="mt-1.5 flex gap-0.5" aria-hidden="true">
            {wave.tasks.map((task) => <span key={task.id} className={cn("h-1 flex-1 rounded-full", task.state === "done" ? "bg-ink-subtle" : "bg-surface-elevated")} />)}
          </span>
        )}
      </span>
      <span aria-label={`${done} of ${total} tasks done`} className="shrink-0 text-xs tabular-nums text-ink-faint">{done}/{total}</span>
    </Link>
  )
}

export function TaskRow({ task }: { task: FactoryTask }) {
  const nowMs = useNowMs()
  return (
    <Link href={taskHref(task.repo, task.id)} className={ROW}>
      <StatusDot tone={taskTone(task)} />
      <span className="min-w-0 flex-1">
        <span className="block truncate text-sm text-ink">{task.title}</span>
        <span className="block truncate text-xs text-ink-faint">{task.question ?? taskStatusLine(task)}</span>
      </span>
      <span className="shrink-0 text-xs tabular-nums text-ink-faint">{compactElapsed(Date.parse(task.at ?? task.createdAt), nowMs)}</span>
    </Link>
  )
}
