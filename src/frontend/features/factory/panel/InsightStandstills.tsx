// The analytics page's view of standstills: how often and how long waves stood still while nobody was asked (contract standstill).
// - Reads `standstills` of the `insights` answer; computes only sums of its figures per week and per plan and week
// - Weeks newest first: one bar per week over all plans, then a table of each plan's causes with their number and time
// - A section that is absent (an older factory release) or covers no wave reads NOT_RECORDED, one without figures says so; never 0
// - A week without a standstill is absent from the answer, so it has no row; an unknown cause shows its raw name
// - Placed by WaveAnalytics inside its own section: no section heading here
"use client"

import type { ReactNode } from "react"
import type { StandstillFigure, StandstillInsight } from "agent-factory/answers"
import { formatDuration } from "@/lib/domain/factory"
import { labelOf, NOT_RECORDED, StackedBarChart, type StackedRow } from "./InsightCharts"

const CAUSE_LABELS: Record<StandstillFigure["cause"], string> = {
  task_interrupted: "task interrupted",
  task_stopped: "task stopped",
  task_blocked: "task blocked",
  tasks_unreachable: "tasks cannot start",
  conflict: "merge conflict",
  gates: "gates failed",
  dirty: "uncommitted changes",
  infra: "infrastructure",
  review_failed: "review failed",
  rejected: "review rejected",
  unrecorded: "cause not recorded",
}
const NOTE = "font-sans text-[9px] text-ink-faint"
const LABEL_CELL = "px-1.5 py-0.5 text-left font-normal"
const FIGURE_CELL = "whitespace-nowrap px-1.5 py-0.5 text-right font-mono tabular-nums"

interface PlanWeek { key: string; week: string; plan: string; figures: StandstillFigure[] }

const causeLabel = (cause: string): string => labelOf(CAUSE_LABELS, cause)
const waveCount = (count: number): string => `${count} ${count === 1 ? "wave" : "waves"}`
const totalMs = (figures: StandstillFigure[]): number => figures.reduce((sum, figure) => sum + figure.ms, 0)

/** Standstills per week, then per plan and week with their causes. `standstills` undefined: the factory release predates them. */
export function StandstillViews({ standstills }: { standstills: StandstillInsight | undefined }): ReactNode {
  if (!standstills || standstills.coveredWaves === 0) {
    return (
      <>
        <p className="text-ink-faint">{NOT_RECORDED}</p>
        {standstills && <UncoveredNote count={standstills.uncoveredWaves} />}
      </>
    )
  }

  const { figures, coveredWaves, uncoveredWaves } = standstills
  const newestFirst = [...figures].sort((first, second) => second.week.localeCompare(first.week))
  return (
    <>
      {figures.length === 0
        ? <p>No standstill recorded in {waveCount(coveredWaves)}.</p>
        : (
          <>
            <StackedBarChart title="Time stood still by week" rows={weekRows(newestFirst)} formatValue={formatDuration} />
            <PlanWeekTable planWeeks={planWeeksOf(newestFirst)} />
            <p className={NOTE}>Weeks start on the Monday shown, UTC. Measured in {waveCount(coveredWaves)}.</p>
          </>
        )}
      <UncoveredNote count={uncoveredWaves} />
    </>
  )
}

function UncoveredNote({ count }: { count: number }) {
  if (count === 0) return null
  return <p className={NOTE}>Not covered: {waveCount(count)} from before run times were recorded.</p>
}

function weekRows(figures: StandstillFigure[]): StackedRow[] {
  return [...Map.groupBy(figures, (figure) => figure.week)].map(([week, weekFigures]) => {
    const byCause = Map.groupBy(weekFigures, (figure) => figure.cause)
    const segments = [...byCause].map(([cause, causeFigures]) => ({ key: cause, label: causeLabel(cause), value: totalMs(causeFigures) }))
    return { key: week, label: week, segments, figure: formatDuration(totalMs(weekFigures)) }
  })
}

function planWeeksOf(figures: StandstillFigure[]): PlanWeek[] {
  const groups = Map.groupBy(figures, ({ week, plan }) => `${week} ${plan}`)
  return [...groups].map(([key, group]) => ({ key, week: group[0].week, plan: group[0].plan, figures: group }))
}

function PlanWeekTable({ planWeeks }: { planWeeks: PlanWeek[] }) {
  return (
    <table aria-label="Standstills by plan and week" className="w-full max-w-md border-collapse text-[12px]">
      <thead className="text-[10px] text-ink-faint">
        <tr>
          <th scope="col" className={LABEL_CELL}>week, plan and cause</th>
          <th scope="col" className={`${LABEL_CELL} text-right`}>standstills</th>
          <th scope="col" className={`${LABEL_CELL} text-right`}>time</th>
        </tr>
      </thead>
      {planWeeks.map(({ key, week, plan, figures }) => (
        <tbody key={key} className="border-t border-divider">
          <tr>
            <th scope="rowgroup" colSpan={3} className={`${LABEL_CELL} text-ink`}>
              <span className="font-mono tabular-nums">{week}</span> <span className="break-words">{plan || "no plan"}</span>
            </th>
          </tr>
          {figures.map(({ cause, count, ms }) => (
            <tr key={cause}>
              <th scope="row" className={`${LABEL_CELL} pl-4`}>{causeLabel(cause)}</th>
              <td className={FIGURE_CELL}>{count}</td>
              <td className={FIGURE_CELL}>{formatDuration(ms)}</td>
            </tr>
          ))}
        </tbody>
      ))}
    </table>
  )
}
