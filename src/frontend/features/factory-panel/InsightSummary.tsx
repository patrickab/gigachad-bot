// The top of the Factory sidebar's Analytics tab: the answer's `summary` of the recent waves against those before.
// - Every sentence and figure is the answer's (`insights-summary.ts` of the factory holds the rules); this file only lays them out
// - A wave named by a finding or as costly opens that wave's own analytics through `onOpenWave`
// - Without a finding it says so, or that too little ran to compare: an empty list never reads as "all is well" by itself
import type { ReactNode } from "react"
import type { InsightFinding, InsightSummary, SummaryWave } from "agent-factory/answers"
import { formatCost, formatDuration } from "@/lib/domain/factory"
import { formatShare, TrendChart } from "./InsightCharts"

export type OpenWave = (wave: { id: string; tag: string }) => void

const DAY_MS = 24 * 60 * 60 * 1000
const GROUPS: readonly { tone: InsightFinding["tone"]; title: string }[] = [
  { tone: "worse", title: "Got worse" },
  { tone: "note", title: "Worth knowing" },
  { tone: "better", title: "Got better" },
]
const TITLE = "font-sans text-[12px] text-ink-faint"
const NOTE = "font-sans text-[10px] text-ink-faint"

export function SummaryViews({ summary, at, onOpenWave }: { summary: InsightSummary; at: string; onOpenWave: OpenWave }): ReactNode {
  const days = (from: string, to: string) => Math.round((Date.parse(to) - Date.parse(from)) / DAY_MS)
  const { from, baselineFrom, recentTasks, baselineTasks, isTooSmall, isBaselineTooSmall, findings, costliest } = summary
  return (
    <>
      <p className={NOTE}>
        Last {days(from, at)} days, {recentTasks} merged tasks, against the {days(baselineFrom, from)} days before, {baselineTasks} merged tasks.
      </p>
      {isTooSmall && <p>Too few merged tasks in the last days to compare.</p>}
      {!isTooSmall && isBaselineTooSmall && <p>Too few merged tasks in the days before to say what got better or worse.</p>}
      {!isTooSmall && !isBaselineTooSmall && findings.length === 0 && <p>Nothing stands out.</p>}
      {GROUPS.map(({ tone, title }) => {
        const shown = findings.filter((finding) => finding.tone === tone)
        return shown.length > 0 && (
          <section key={tone} aria-label={title} className="flex flex-col gap-2">
            <h3 className={TITLE}>{title}</h3>
            <ul className="flex flex-col gap-3">
              {shown.map((finding) => <Finding key={finding.key} finding={finding} onOpenWave={onOpenWave} />)}
            </ul>
          </section>
        )
      })}
      {summary.days.length > 1 && <DailyTrend days={summary.days} />}
      {costliest.length > 0 && (
        <section aria-label="Unusually expensive waves" className="flex flex-col gap-1">
          <h3 className={TITLE}>Unusually expensive waves</h3>
          <ul className="flex flex-col gap-2">
            {costliest.map((wave) => (
              <li key={wave.wave} className="-ml-1 flex flex-col items-start">
                <WaveButton wave={wave} onOpenWave={onOpenWave} />
                <span className="px-1 text-[11px]">{wave.figure}</span>
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  )
}

function Finding({ finding, onOpenWave }: { finding: InsightFinding; onOpenWave: OpenWave }) {
  return (
    <li className="flex flex-col gap-0.5">
      <span className="text-[13px] text-ink">{finding.title}</span>
      <span className="text-[11px]">{finding.detail}</span>
      {finding.waves.length > 0 && (
        <span className="-ml-1 flex flex-wrap gap-x-2">
          {finding.waves.map((wave) => (
            <span key={wave.wave} className="flex min-w-0 max-w-full items-baseline">
              <WaveButton wave={wave} onOpenWave={onOpenWave} />
              <span className="shrink-0 text-[10px] text-ink-faint">{wave.figure}</span>
            </span>
          ))}
        </span>
      )}
    </li>
  )
}

function WaveButton({ wave, onOpenWave }: { wave: SummaryWave; onOpenWave: OpenWave }) {
  return (
    <button
      type="button"
      title={`Analytics of ${wave.tag}`}
      onClick={() => onOpenWave({ id: wave.wave, tag: wave.tag })}
      className="min-w-0 max-w-full truncate rounded px-1 text-left text-[11px] text-ink underline decoration-ink-faint underline-offset-2 hover:bg-hover"
    >
      {wave.tag}
    </button>
  )
}

function DailyTrend({ days }: { days: InsightSummary["days"] }) {
  const points = (value: (day: InsightSummary["days"][number]) => number | null) =>
    days.map((day) => ({ key: day.day, label: day.day.slice("YYYY-".length), value: value(day) }))
  return (
    <section aria-label="Trend" className="flex flex-col gap-2">
      <h3 className={TITLE}>By day, the latest as a figure</h3>
      <div className="grid grid-cols-[repeat(auto-fit,minmax(11rem,1fr))] gap-3">
        <TrendChart title="Cost per merged task" points={points((day) => day.costPerTask)} formatValue={formatCost} />
        <TrendChart title="Time per task, median" points={points((day) => day.taskMs)} formatValue={formatDuration} />
        <TrendChart title="Tasks sent back" points={points((day) => day.sentBackShare)} formatValue={formatShare} />
      </div>
    </section>
  )
}
