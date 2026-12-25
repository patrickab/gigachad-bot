// Graphical charts for the Factory sidebar's Analytics tab: horizontal bars, bars switchable to box plots, stacked bars and a small trend.
// - Knows nothing of the factory's insights answer: the Analytics views map it onto rows and points (contracts insights-ui, insights-metrics-ui)
// - A null value is unknown: it reads "unknown" ("not recorded" in the stacked chart and the newer views) and never draws as a 0 bar or a 0 point
// - Stacked segments are told apart by ink tone, assigned per segment key in order of first appearance; twelve tones, repeating beyond twelve keys
// - Drawn with sized elements and SVG in ink tones only; words in Outfit, figures in JetBrains Mono with tabular digits
"use client"

import { useState, type ReactNode } from "react"
import { cn } from "@/lib/utils"

/** What a box plot draws; the factory's `FiveNumbers` is assignable to it. */
export interface BoxSummary { min: number; q1: number; median: number; q3: number; max: number }
/** A marked point (an outlier of the answer, above its role's threshold); `onSelect` opens its agent window. */
export interface ChartPoint { key: string; label: string; value: number; onSelect?: () => void }
/** One row of a horizontal chart. value null: unknown, shown as the word "unknown", never as a 0 bar. */
export interface ChartRow { key: string; label: string; value: number | null; distribution?: BoxSummary | null; outliers?: ChartPoint[] }

interface ChartProps { title: string; rows: ChartRow[]; formatValue: (value: number) => string }
interface TrendPoint { key: string; label: string; value: number | null }

export interface StackedSegment { key: string; label: string; value: number }
/** segments null: not recorded, drawn as no bar. figure: the text right of the bar (e.g. a cache share); a null-segments row without one shows NOT_RECORDED. */
export interface StackedRow { key: string; label: string; segments: StackedSegment[] | null; figure?: string }

/** The word every new view shows for a null figure. */
export const NOT_RECORDED = "not recorded"

/** `format(value)`, or NOT_RECORDED for null. */
export function formatRecorded(value: number | null, format: (value: number) => string): string {
  return value === null ? NOT_RECORDED : format(value)
}

/** The label for `key`; a key without one keeps its raw name. */
export const labelOf = (labels: Record<string, string>, key: string): string => labels[key] ?? key

/** The present entries of a partial record (the answer's per-role figures), in the answer's key order. */
export function presentEntries<K extends string, V>(record: Partial<Record<K, V>>): [K, V][] {
  return Object.entries(record).filter((entry) => entry[1] !== undefined) as [K, V][]
}

/** 0..1 as a whole percent, e.g. 0.42 -> "42%". */
export const formatShare = (share: number): string => `${Math.round(share * 100)}%`

const UNKNOWN = "unknown"
const INK_STEPS = ["bg-ink", "bg-ink-muted", "bg-ink-faint", "bg-divider"]
// Fainter repeats of the ink steps keep up to twelve segments apart
const SEGMENT_TONES = [...INK_STEPS, ...INK_STEPS.map((step) => `${step} opacity-60`), ...INK_STEPS.map((step) => `${step} opacity-30`)]
const LABEL_CLASS = "w-24 shrink-0 truncate font-sans text-[10px] text-ink-muted"
const FIGURE_CLASS = "w-16 shrink-0 text-right font-mono text-[12px] tabular-nums"
const TRACK_CLASS = "relative h-3 min-w-0 flex-1"
const TREND_WIDTH = 240
const TREND_HEIGHT = 48
const TREND_INSET = 4

/** Horizontal bars, lengths relative to the largest known value of its rows. */
export function BarChart({ title, rows, formatValue }: ChartProps): ReactNode {
  return (
    <ChartFrame title={title}>
      <BarRows rows={rows} formatValue={formatValue} />
    </ChartFrame>
  )
}

/** Bars by default; one toggle in its title row switches this chart alone to horizontal box plots on one axis shared by its rows,
 *  whiskers at min/max, outliers as points on them. A row whose distribution is null or absent shows "unknown" in box mode. */
export function DistributionChart({ title, rows, formatValue }: ChartProps): ReactNode {
  const [isBoxMode, setBoxMode] = useState(false)
  const toggle = (
    <button
      type="button"
      aria-pressed={isBoxMode}
      onClick={() => setBoxMode((wasBoxMode) => !wasBoxMode)}
      className="rounded px-1 font-sans text-[10px] text-ink-faint hover:bg-hover"
    >
      {isBoxMode ? "Bars" : "Box plots"}
    </button>
  )
  return (
    <ChartFrame title={title} action={toggle}>
      {isBoxMode ? <BoxRows rows={rows} formatValue={formatValue} /> : <BarRows rows={rows} formatValue={formatValue} />}
    </ChartFrame>
  )
}

/** A small chart of one value per point in time, oldest first; a null value is a gap, never 0. */
export function TrendChart({ title, points, formatValue }: { title: string; points: TrendPoint[]; formatValue: (value: number) => string }): ReactNode {
  const knownValues = points.flatMap((point) => (point.value === null ? [] : [point.value]))
  const latestKnown = [...points].reverse().find((point) => point.value !== null)
  const headline = latestKnown?.value == null ? UNKNOWN : formatValue(latestKnown.value)
  const scale = trendScale(points.length, knownValues)
  const segments = knownSegments(points)

  return (
    <ChartFrame title={title}>
      <div className="font-mono text-[15px] tabular-nums text-ink">{headline}</div>
      <svg
        role="img"
        aria-label={points.map((point) => `${point.label}: ${point.value === null ? UNKNOWN : formatValue(point.value)}`).join(", ")}
        viewBox={`0 0 ${TREND_WIDTH} ${TREND_HEIGHT}`}
        className="h-12 w-full max-w-[240px] text-ink-muted"
      >
        {segments.map((segment) => (
          <polyline
            key={segment[0].point.key}
            points={segment.map(({ index, value }) => `${scale.x(index)},${scale.y(value)}`).join(" ")}
            fill="none"
            stroke="currentColor"
            strokeWidth={1}
          />
        ))}
        {segments.flat().map(({ point, index, value }) => (
          <circle key={point.key} cx={scale.x(index)} cy={scale.y(value)} r={2} fill="currentColor">
            <title>{`${point.label}: ${formatValue(value)}`}</title>
          </circle>
        ))}
      </svg>
      {points.length > 0 && (
        <div className="flex max-w-[240px] justify-between font-mono text-[9px] tabular-nums text-ink-faint">
          <span>{points[0].label}</span>
          {points.length > 1 && <span>{points[points.length - 1].label}</span>}
        </div>
      )}
    </ChartFrame>
  )
}

/** Horizontal stacked bars; a row's length is its segments' sum relative to the largest row sum.
 *  A legend names the segments, hover on a segment shows its label and formatted value. */
export function StackedBarChart({ title, rows, formatValue, note }: {
  title: string
  rows: StackedRow[]
  formatValue: (value: number) => string
  note?: string
}): ReactNode {
  const legend = segmentLegend(rows)
  const toneOf = (segmentKey: string) => SEGMENT_TONES[legend.findIndex((entry) => entry.key === segmentKey) % SEGMENT_TONES.length]
  const rowSum = (segments: StackedSegment[]) => segments.reduce((sum, segment) => sum + segment.value, 0)
  const largestSum = Math.max(0, ...rows.flatMap((row) => (row.segments === null ? [] : [rowSum(row.segments)])))

  return (
    <ChartFrame title={title}>
      {rows.map((row) => {
        if (row.segments === null) return <ChartLine key={row.key} label={row.label} figure={row.figure ?? NOT_RECORDED}>{null}</ChartLine>
        const sum = rowSum(row.segments)
        const widthPercent = largestSum > 0 ? (sum / largestSum) * 100 : 0
        return (
          <ChartLine key={row.key} label={row.label} figure={row.figure ?? ""}>
            <div data-chart="stack" className="absolute inset-y-0.5 left-0 flex overflow-hidden rounded-sm" style={{ width: `${widthPercent}%` }}>
              {row.segments.map((segment) => (
                <div
                  key={segment.key}
                  data-chart="segment"
                  title={`${segment.label}: ${formatValue(segment.value)}`}
                  className={cn("h-full", toneOf(segment.key))}
                  style={{ width: `${sum > 0 ? (segment.value / sum) * 100 : 0}%` }}
                />
              ))}
            </div>
          </ChartLine>
        )
      })}
      <div className="flex flex-wrap gap-x-2 gap-y-0.5 pt-0.5 font-sans text-[9px] text-ink-faint">
        {legend.map((entry) => (
          <span key={entry.key} className="flex items-center gap-1">
            <span className={cn("size-2 rounded-sm", toneOf(entry.key))} />
            {entry.label}
          </span>
        ))}
      </div>
      {note && <div className="font-sans text-[9px] text-ink-faint">{note}</div>}
    </ChartFrame>
  )
}

/** Each segment key once, in order of first appearance across the rows. */
function segmentLegend(rows: StackedRow[]): { key: string; label: string }[] {
  const legend = new Map<string, string>()
  for (const segment of rows.flatMap((row) => row.segments ?? [])) {
    if (!legend.has(segment.key)) legend.set(segment.key, segment.label)
  }
  return [...legend].map(([key, label]) => ({ key, label }))
}

function ChartFrame({ title, action, children }: { title: string; action?: ReactNode; children: ReactNode }) {
  return (
    <figure className="flex flex-col gap-1">
      <figcaption className="flex items-baseline justify-between gap-2 font-sans text-[12px] text-ink">
        <span>{title}</span>
        {action}
      </figcaption>
      <div className="flex flex-col gap-0.5 border-l border-divider pl-2">{children}</div>
    </figure>
  )
}

function ChartLine({ label, figure, children }: { label: string; figure: string; children: ReactNode }) {
  return (
    <div className="flex items-center gap-2">
      <span className={LABEL_CLASS} title={label}>{label}</span>
      <div className={TRACK_CLASS}>{children}</div>
      <span className={cn(FIGURE_CLASS, figure === UNKNOWN || figure === NOT_RECORDED ? "font-sans text-ink-faint" : "text-ink")}>{figure}</span>
    </div>
  )
}

function BarRows({ rows, formatValue }: { rows: ChartRow[]; formatValue: (value: number) => string }) {
  const largestKnown = Math.max(0, ...rows.flatMap((row) => (row.value === null ? [] : [row.value])))
  return rows.map((row) => {
    const isKnown = row.value !== null
    const widthPercent = isKnown && largestKnown > 0 ? (row.value! / largestKnown) * 100 : 0
    return (
      <ChartLine key={row.key} label={row.label} figure={isKnown ? formatValue(row.value!) : UNKNOWN}>
        {isKnown && <div data-chart="bar" className="absolute inset-y-0.5 left-0 rounded-sm bg-ink-muted" style={{ width: `${widthPercent}%` }} />}
      </ChartLine>
    )
  })
}

function BoxRows({ rows, formatValue }: { rows: ChartRow[]; formatValue: (value: number) => string }) {
  const axis = sharedAxis(rows)
  return (
    <>
      {rows.map((row) => {
        const box = row.distribution
        if (!box || !axis) return <ChartLine key={row.key} label={row.label} figure={UNKNOWN}>{null}</ChartLine>
        return (
          <ChartLine key={row.key} label={row.label} figure={formatValue(box.median)}>
            <BoxPlot box={box} outliers={row.outliers ?? []} toPercent={axis.toPercent} formatValue={formatValue} />
          </ChartLine>
        )
      })}
      {axis && (
        <div className="flex items-center gap-2 font-mono text-[9px] tabular-nums text-ink-faint">
          <span className="w-24 shrink-0" />
          <div className="flex min-w-0 flex-1 justify-between">
            <span>{formatValue(axis.start)}</span>
            <span>{formatValue(axis.end)}</span>
          </div>
          <span className="w-16 shrink-0" />
        </div>
      )}
    </>
  )
}

function BoxPlot({ box, outliers, toPercent, formatValue }: {
  box: BoxSummary
  outliers: ChartPoint[]
  toPercent: (value: number) => number
  formatValue: (value: number) => string
}) {
  const span = (from: number, to: number) => ({ left: `${toPercent(from)}%`, width: `${toPercent(to) - toPercent(from)}%` })
  return (
    <>
      <div className="absolute top-1/2 h-px bg-ink-faint" style={span(box.min, box.max)} />
      <div className="absolute inset-y-0 w-px bg-ink-faint" style={{ left: `${toPercent(box.min)}%` }} />
      <div className="absolute inset-y-0 w-px bg-ink-faint" style={{ left: `${toPercent(box.max)}%` }} />
      <div className="absolute inset-y-0 border border-ink-muted bg-divider" style={span(box.q1, box.q3)} />
      <div className="absolute inset-y-0 w-0.5 bg-ink" style={{ left: `${toPercent(box.median)}%` }} />
      {outliers.map((point) => (
        <OutlierPoint key={point.key} point={point} leftPercent={toPercent(point.value)} formatValue={formatValue} />
      ))}
    </>
  )
}

function OutlierPoint({ point, leftPercent, formatValue }: { point: ChartPoint; leftPercent: number; formatValue: (value: number) => string }) {
  const description = `${point.label}: ${formatValue(point.value)}`
  const placement = { left: `${leftPercent}%` }
  const dotClass = "absolute top-1/2 size-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-ink-muted"
  if (!point.onSelect) return <span role="img" aria-label={description} title={description} className={dotClass} style={placement} />
  return (
    <button
      type="button"
      aria-label={description}
      title={description}
      onClick={point.onSelect}
      className={cn(dotClass, "cursor-pointer hover:bg-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-faint")}
      style={placement}
    />
  )
}

/** One axis for every box and outlier of the rows; null when no row has a distribution. */
function sharedAxis(rows: ChartRow[]): { start: number; end: number; toPercent: (value: number) => number } | null {
  const drawnValues = rows.flatMap((row) => {
    if (!row.distribution) return []
    const outlierValues = (row.outliers ?? []).map((point) => point.value)
    return [row.distribution.min, row.distribution.max, ...outlierValues]
  })
  if (drawnValues.length === 0) return null
  const start = Math.min(...drawnValues)
  const end = Math.max(...drawnValues)
  const extent = end - start
  const toPercent = (value: number) => (extent === 0 ? 50 : ((value - start) / extent) * 100)
  return { start, end, toPercent }
}

/** Runs of consecutive known points; a null point ends a run, so the line breaks there. */
function knownSegments(points: TrendPoint[]): { point: TrendPoint; index: number; value: number }[][] {
  const segments: { point: TrendPoint; index: number; value: number }[][] = []
  let currentSegment: { point: TrendPoint; index: number; value: number }[] = []
  points.forEach((point, index) => {
    if (point.value === null) {
      if (currentSegment.length > 0) segments.push(currentSegment)
      currentSegment = []
      return
    }
    currentSegment.push({ point, index, value: point.value })
  })
  if (currentSegment.length > 0) segments.push(currentSegment)
  return segments
}

/** Point index and value to SVG coordinates; an unknown point keeps its slot on the x axis. */
function trendScale(pointCount: number, knownValues: number[]) {
  const lowest = Math.min(...knownValues)
  const highest = Math.max(...knownValues)
  const drawableWidth = TREND_WIDTH - 2 * TREND_INSET
  const drawableHeight = TREND_HEIGHT - 2 * TREND_INSET
  const x = (index: number) => (pointCount <= 1 ? TREND_WIDTH / 2 : TREND_INSET + (index / (pointCount - 1)) * drawableWidth)
  const y = (value: number) => (highest === lowest ? TREND_HEIGHT / 2 : TREND_INSET + ((highest - value) / (highest - lowest)) * drawableHeight)
  return { x, y }
}
