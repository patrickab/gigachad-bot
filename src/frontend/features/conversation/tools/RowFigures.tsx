// The figures at the end of a tool row, the same two columns in every kind of row: the result's size, the run time.
"use client"

import { useNowMs } from "@/hooks/useNowMs"
import { formatDuration, formatTokenEstimate } from "./format"
import { runResultText } from "./ToolRowFrame"
import type { ToolRun } from "./types"

/** Shorter runs show no time: most reads and edits take a few ms. */
const SHOWN_DURATION_MS = 1000

/** Both cells stand in every row, also empty, so the figures of all rows align. */
export function RowFigures({ run }: { run: ToolRun | undefined }) {
  const isRunning = run?.running === true
  const resultChars = run?.result?.shortened?.chars ?? runResultText(run)?.length ?? 0
  return (
    <>
      <span className="pi-activity-row-tokens" title="Estimated tokens the result adds to the agent's context">
        {run !== undefined && !isRunning && formatTokenEstimate(resultChars)}
      </span>
      <span className="pi-activity-row-duration">
        {isRunning ? run.startedAt !== undefined && <RunningTime startedAt={run.startedAt} /> : <RunTime durationMs={run?.durationMs} />}
      </span>
    </>
  )
}

function RunTime({ durationMs }: { durationMs: number | undefined }) {
  return durationMs !== undefined && durationMs >= SHOWN_DURATION_MS ? formatDuration(durationMs) : null
}

/** Counts up in whole seconds; a component of its own so the tick renders nothing else of the row. */
function RunningTime({ startedAt }: { startedAt: string }) {
  const elapsedSeconds = Math.floor((useNowMs(1000) - Date.parse(startedAt)) / 1000)
  if (elapsedSeconds < 1) return null
  return elapsedSeconds < 10 ? `${elapsedSeconds}s` : formatDuration(elapsedSeconds * 1000)
}
