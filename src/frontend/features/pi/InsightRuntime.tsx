// The Analytics tab's runtime views (contract insights-metrics-ui): where a scope's wall time went, and how parallel it ran.
// - One stacked bar of the ten runtime segments in the answer's order, each segment's absolute time on hover
// - Gate time expands to its kinds with runs, queue and run time, and each kind's steps
// - Effective parallelism and coders running as figures; over all waves also a one-row box plot (./InsightCharts toggle)
// - Computes no figure; a null reads "not recorded"; an unknown segment or gate kind shows its raw name
"use client"

import { useState, type ReactNode } from "react"
import type { InsightsMetrics, Parallelism, RuntimeBreakdown } from "@/lib/domain/factoryInsights"
import type { OpenAgentWindow } from "./agentWindow"
import { DistributionChart, formatRecorded, NOT_RECORDED, StackedBarChart, type StackedRow } from "./InsightCharts"
import { formatDuration } from "./subagents"

const SEGMENT_LABELS: Record<string, string> = {
  beforeFirstTask: "before first task",
  agentsRunning: "agents running",
  slotWait: "slot wait",
  gateQueue: "gate queue",
  gateRun: "gate run",
  reviewWait: "review wait",
  answerWait: "answer wait",
  landing: "landing",
  idle: "idle",
  unaccounted: "unaccounted",
}
const GATE_KIND_LABELS: Record<string, string> = {
  task: "task gate",
  merge: "merge gate",
  plan: "plan gate",
  landing: "landing gate",
}
const FIGURE_CELL = "whitespace-nowrap px-1.5 py-0.5 text-right font-mono tabular-nums"
const LABEL_CELL = "whitespace-nowrap px-1.5 py-0.5 text-left"

const formatParallelism = (value: number) => `${value.toFixed(1)}×`
const formatCoders = (value: number) => value.toFixed(1)
const formatPeak = (value: number) => String(value)

function labelOf(labels: Record<string, string>, key: string): string {
  return labels[key] ?? key
}

/** Runtime breakdown with its gates, then effective parallelism. */
export function RuntimeViews({ metrics, isAllWaves }: {
  metrics: InsightsMetrics
  isAllWaves: boolean
  openAgentWindow: OpenAgentWindow | null
}): ReactNode {
  return (
    <>
      <RuntimeBreakdownChart runtime={metrics.runtime} />
      {metrics.runtime && metrics.runtime.gates.length > 0 && <GateBreakdown gates={metrics.runtime.gates} />}
      <ParallelismView parallelism={metrics.parallelism} isAllWaves={isAllWaves} />
    </>
  )
}

function RuntimeBreakdownChart({ runtime }: { runtime: RuntimeBreakdown | null }) {
  const row: StackedRow = {
    key: "wall",
    label: "wall time",
    segments: runtime?.segments.map(({ segment, ms }) => ({ key: segment, label: labelOf(SEGMENT_LABELS, segment), value: ms })) ?? null,
    figure: runtime ? formatDuration(runtime.wallMs) : undefined,
  }
  return <StackedBarChart title="Wall time by segment" rows={[row]} formatValue={formatDuration} />
}

function GateBreakdown({ gates }: { gates: RuntimeBreakdown["gates"] }) {
  const [isOpen, setOpen] = useState(false)
  return (
    <div className="flex flex-col gap-1">
      <button
        type="button"
        aria-expanded={isOpen}
        onClick={() => setOpen((wasOpen) => !wasOpen)}
        className="self-start rounded px-1 font-sans text-[10px] text-ink-faint hover:bg-hover"
      >
        {isOpen ? "Hide gate time by kind" : "Gate time by kind"}
      </button>
      {isOpen && (
        <div className="overflow-x-auto">
          <table aria-label="Gate time by kind" className="border-collapse font-sans text-[12px]">
            <thead className="text-[10px] text-ink-faint">
              <tr>
                {["gate", "runs", "queue", "run"].map((label) => (
                  <th key={label} scope="col" className={`${LABEL_CELL} font-normal`}>{label}</th>
                ))}
              </tr>
            </thead>
            {gates.map((gate) => (
              <tbody key={gate.kind}>
                <tr>
                  <th scope="row" className={`${LABEL_CELL} font-normal text-ink`}>{labelOf(GATE_KIND_LABELS, gate.kind)}</th>
                  <td className={FIGURE_CELL}>{gate.runs}</td>
                  <td className={FIGURE_CELL}>{formatDuration(gate.queueMs)}</td>
                  <td className={FIGURE_CELL}>{formatDuration(gate.runMs)}</td>
                </tr>
                {gate.steps.map((step) => (
                  <tr key={step.step} className="text-ink-muted">
                    <td className={`${LABEL_CELL} pl-4 text-[10px]`}>{step.step}</td>
                    <td />
                    <td />
                    <td className={FIGURE_CELL}>{formatDuration(step.ms)}</td>
                  </tr>
                ))}
              </tbody>
            ))}
          </table>
        </div>
      )}
    </div>
  )
}

function ParallelismView({ parallelism, isAllWaves }: { parallelism: Parallelism; isAllWaves: boolean }) {
  const { distribution } = parallelism
  return (
    <div className="flex flex-col gap-1">
      <div className="flex flex-wrap gap-4">
        <Figure label="Effective parallelism" value={formatRecorded(parallelism.value, formatParallelism)} />
        <Figure label="Coders running, average" value={formatRecorded(parallelism.codersAverage, formatCoders)} />
        <Figure label="Coders running, peak" value={formatRecorded(parallelism.codersPeak, formatPeak)} />
      </div>
      <p className="font-sans text-[9px] text-ink-faint">Agent time over wave time{isAllWaves ? ", median over waves" : ""}.</p>
      {isAllWaves && distribution && (
        <DistributionChart
          title="Parallelism over waves"
          rows={[{ key: "waves", label: "waves", value: distribution.median, distribution }]}
          formatValue={formatParallelism}
        />
      )}
    </div>
  )
}

function Figure({ label, value }: { label: string; value: string }) {
  const figureClass = value === NOT_RECORDED ? "font-sans text-ink-faint" : "font-mono tabular-nums text-ink"
  return (
    <div className="flex flex-col">
      <span className="font-sans text-[10px] text-ink-faint">{label}</span>
      <span aria-label={label} className={`${figureClass} text-[12px]`}>{value}</span>
    </div>
  )
}
