// The analytics page's runtime views: where the wall time went, the gate time by kind and step, and how parallel the waves ran.
// Over several waves the coders figures are the median average and the highest peak; an unrecorded figure reads "not recorded".
"use client"

import { useState, type ReactNode } from "react"
import { RUNTIME_PARTS, type GateKind, type GateTime, type ParallelismInsight, type RuntimeBreakdown } from "agent-factory/answers"
import { DistributionChart, formatRecorded, labelOf, NOT_RECORDED, presentEntries, StackedBarChart, type StackedRow } from "./InsightCharts"
import { formatDuration } from "@/lib/domain/factory"

const PART_LABELS: Record<string, string> = {
  landing: "landing",
  gateRun: "gate run",
  orchestrating: "orchestrating",
  agents: "agents running",
  gateQueue: "gate queue",
  reviewWait: "review wait",
  answerWait: "answer wait",
  slotWait: "slot wait",
  unaccounted: "unaccounted",
}
const GATE_KIND_LABELS: Record<string, string> = {
  task: "task gate",
  merge: "merge gate",
  merge_batch: "merge batch",
  plan: "plan gate",
  landing: "landing gate",
  proof: "proof gate",
}
const FIGURE_CELL = "whitespace-nowrap px-1.5 py-0.5 text-right font-mono tabular-nums"
const LABEL_CELL = "whitespace-nowrap px-1.5 py-0.5 text-left"

const formatParallelism = (value: number) => `${value.toFixed(1)}×`
const formatCoders = (value: number) => value.toFixed(1)
const formatPeak = (value: number) => String(value)

export function RuntimeViews({ runtime, parallelism, isAllWaves }: {
  runtime: RuntimeBreakdown | null
  parallelism: ParallelismInsight
  isAllWaves: boolean
}): ReactNode {
  const hasGates = runtime !== null && (presentEntries(runtime.gates).length > 0 || runtime.steps.length > 0)
  return (
    <>
      <RuntimeBreakdownChart runtime={runtime} />
      {hasGates && <GateBreakdown runtime={runtime} />}
      <ParallelismView parallelism={parallelism} isAllWaves={isAllWaves} />
    </>
  )
}

function RuntimeBreakdownChart({ runtime }: { runtime: RuntimeBreakdown | null }) {
  const segments = runtime && RUNTIME_PARTS.map((part) => ({ key: part, label: labelOf(PART_LABELS, part), value: runtime.parts[part].ms }))
  const row: StackedRow = { key: "wall", label: "wall time", segments, figure: runtime ? formatDuration(runtime.wallMs) : undefined }
  return <StackedBarChart title="Wall time by part" rows={[row]} formatValue={formatDuration} />
}

function GateBreakdown({ runtime }: { runtime: RuntimeBreakdown }) {
  const [isOpen, setOpen] = useState(false)
  const gates = presentEntries<GateKind, GateTime>(runtime.gates)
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
                {["gate", "runs", "failed", "queue", "run"].map((label) => (
                  <th key={label} scope="col" className={`${LABEL_CELL} font-normal`}>{label}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {gates.map(([kind, gate]) => (
                <tr key={kind}>
                  <th scope="row" className={`${LABEL_CELL} font-normal text-ink`}>{labelOf(GATE_KIND_LABELS, kind)}</th>
                  <td className={FIGURE_CELL}>{gate.runs}</td>
                  <td className={FIGURE_CELL}>{gate.failed}</td>
                  <td className={FIGURE_CELL}>{formatDuration(gate.queueMs)}</td>
                  <td className={FIGURE_CELL}>{formatDuration(gate.runMs)}</td>
                </tr>
              ))}
            </tbody>
            {runtime.steps.length > 0 && (
              <tbody>
                {runtime.steps.map((step) => (
                  <tr key={step.name} className="text-ink-muted">
                    <td className={`${LABEL_CELL} pl-4 text-[10px]`}>{step.name}</td>
                    <td className={FIGURE_CELL}>{step.runs}</td>
                    <td />
                    <td />
                    <td className={FIGURE_CELL}>{formatDuration(step.ms)}</td>
                  </tr>
                ))}
              </tbody>
            )}
          </table>
        </div>
      )}
    </div>
  )
}

function medianOf(values: number[]): number | null {
  if (values.length === 0) return null
  const sorted = values.toSorted((first, second) => first - second)
  const middle = (sorted.length - 1) / 2
  return (sorted[Math.floor(middle)] + sorted[Math.ceil(middle)]) / 2
}

function ParallelismView({ parallelism, isAllWaves }: { parallelism: ParallelismInsight; isAllWaves: boolean }) {
  const { box } = parallelism
  const effective = isAllWaves ? box?.median ?? null : parallelism.waves[0]?.effective ?? null
  const averages = parallelism.waves.flatMap((wave) => wave.codersAverage ?? [])
  const peaks = parallelism.waves.flatMap((wave) => wave.codersPeak ?? [])
  const highestPeak = peaks.length > 0 ? Math.max(...peaks) : null
  return (
    <div className="flex flex-col gap-1">
      <div className="flex flex-wrap gap-4">
        <Figure label="Effective parallelism" value={formatRecorded(effective, formatParallelism)} />
        <Figure label="Coders running, average" value={formatRecorded(medianOf(averages), formatCoders)} />
        <Figure label="Coders running, peak" value={formatRecorded(highestPeak, formatPeak)} />
      </div>
      <p className="font-sans text-[9px] text-ink-faint">
        Agent time over wave time{isAllWaves ? ", median over waves. Coders: median of the waves' averages, highest peak of any wave" : ""}.
      </p>
      {isAllWaves && box && (
        <DistributionChart
          title="Parallelism over waves"
          rows={[{ key: "waves", label: "waves", value: box.median, distribution: box }]}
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
