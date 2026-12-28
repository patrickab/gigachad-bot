// Charts and the small parts the views of the factory's analytics page share, in ink tones: horizontal bars, box plots,
// stacked bars, a trend, and the row, axis, figure, text toggle and note style they are built from.
// A null value reads "unknown" ("not recorded" in the stacked chart) and never draws as 0.
"use client"

import { useState, type ComponentProps, type ReactNode } from "react"
import { cn } from "@/lib/utils"

export interface BoxSummary { min: number; q1: number; median: number; q3: number; max: number }
export interface ChartPoint { key: string; label: string; value: number; onSelect?: () => void }
export interface ChartRow { key: string; label: string; value: number | null; distribution?: BoxSummary | null; outliers?: ChartPoint[] }

interface ChartProps { title: string; rows: ChartRow[]; formatValue: (value: number) => string }
interface TrendPoint { key: string; label: string; value: number | null }

export interface StackedSegment { key: string; label: string; value: number }
/** `figure` is the text right of the bar. */
export interface StackedRow { key: string; label: string; segments: StackedSegment[] | null; figure?: string }

export const UNKNOWN = "unknown"
export const NOT_RECORDED = "not recorded"
export const NOTE = "font-sans text-[9px] text-ink-faint"

export function formatRecorded(value: number | null, format: (value: number) => string): string {
  return value === null ? NOT_RECORDED : format(value)
}

/** A key without a label keeps its raw name. */
export const labelOf = (labels: Record<string, string>, key: string): string => labels[key] ?? key

export function presentEntries<K extends string, V>(record: Partial<Record<K, V>>): [K, V][] {
  return Object.entries(record).filter((entry) => entry[1] !== undefined) as [K, V][]
}

export const formatShare = (share: number): string => `${Math.round(share * 100)}%`

const isMissing = (figure: string): boolean => figure === UNKNOWN || figure === NOT_RECORDED

const INK_STEPS = ["bg-ink", "bg-ink-muted", "bg-ink-faint", "bg-divider"]
// Fainter repeats of the ink steps keep up to twelve segments apart
const SEGMENT_TONES = [...INK_STEPS, ...INK_STEPS.map((step) => `${step} opacity-60`), ...INK_STEPS.map((step) => `${step} opacity-30`)]
const LABEL_WIDTH = "w-24 shrink-0"
const FIGURE_WIDTH = "w-16 shrink-0"
export const CHART_LINE = "flex items-center gap-2"
const TREND_WIDTH = 240
const TREND_HEIGHT = 48
const TREND_INSET = 4

/** Bars, switchable to box plots on one shared axis: whiskers at min and max, outliers as points. */
export function DistributionChart({ title, rows, formatValue }: ChartProps): ReactNode {
  const [isBoxMode, setBoxMode] = useState(false)
  const toggle = (
    <TextToggle aria-pressed={isBoxMode} onClick={() => setBoxMode((wasBoxMode) => !wasBoxMode)}>
      {isBoxMode ? "Bars" : "Box plots"}
    </TextToggle>
  )
  return (
    <ChartFrame title={title} action={toggle}>
      {isBoxMode ? <BoxRows rows={rows} formatValue={formatValue} /> : <BarRows rows={rows} formatValue={formatValue} />}
    </ChartFrame>
  )
}

/** `points` come oldest first; a null value is a gap. */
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
          <circle key={point.key} cx={scale.x(index)} cy={scale.y(value)} r={2} fill="currentColor" />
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

/** A row's length is its segments' sum relative to the largest row sum. */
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
                  role="img"
                  aria-label={`${segment.label}: ${formatValue(segment.value)}`}
                  className={cn("h-full", toneOf(segment.key))}
                  style={{ width: `${sum > 0 ? (segment.value / sum) * 100 : 0}%` }}
                />
              ))}
            </div>
          </ChartLine>
        )
      })}
      <div className={cn(NOTE, "flex flex-wrap gap-x-2 gap-y-0.5 pt-0.5")}>
        {legend.map((entry) => (
          <span key={entry.key} className="flex items-center gap-1">
            <span className={cn("size-2 rounded-sm", toneOf(entry.key))} />
            {entry.label}
          </span>
        ))}
      </div>
      {note && <div className={NOTE}>{note}</div>}
    </ChartFrame>
  )
}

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

/** A button of plain small text that switches a view; the caller gives its `aria-pressed` or `aria-expanded`. */
export function TextToggle({ className, ...props }: Omit<ComponentProps<"button">, "type">): ReactNode {
  return <button type="button" className={cn("rounded px-1 font-sans text-[10px] text-ink-faint hover:bg-hover", className)} {...props} />
}

/** A figure under its label. */
export function Figure({ label, value, isLarge = false }: { label: string; value: string; isLarge?: boolean }): ReactNode {
  const figureClass = isMissing(value) ? "font-sans text-ink-faint" : "font-mono tabular-nums text-ink"
  return (
    <div className="flex flex-col">
      <span className="text-[10px] text-ink-faint">{label}</span>
      <span aria-label={label} className={`${figureClass} ${isLarge ? "text-[15px]" : "text-[12px]"}`}>{value}</span>
    </div>
  )
}

/** Label, track and figure of one line; the element around them has the class `CHART_LINE`, `children` lie on the track. */
export function ChartLineCells({ label, figure, children }: { label: string; figure: string; children: ReactNode }): ReactNode {
  return (
    <>
      <span className={cn(LABEL_WIDTH, "truncate font-sans text-[10px] text-ink-muted")}>{label}</span>
      <span className="relative h-3 min-w-0 flex-1">{children}</span>
      <span className={cn(FIGURE_WIDTH, "text-right font-mono text-[12px] tabular-nums", isMissing(figure) ? "font-sans text-ink-faint" : "text-ink")}>
        {figure}
      </span>
    </>
  )
}

function ChartLine({ label, ...cells }: { label: string; figure: string; children: ReactNode }) {
  return <div role="group" aria-label={label} className={CHART_LINE}><ChartLineCells label={label} {...cells} /></div>
}

/** The ticks below chart lines, spread evenly over the width of their tracks. */
export function ChartAxis({ ticks }: { ticks: string[] }): ReactNode {
  return (
    <div className={cn(CHART_LINE, "font-mono text-[9px] tabular-nums text-ink-faint")}>
      <span className={LABEL_WIDTH} />
      <div className="flex min-w-0 flex-1 justify-between">
        {ticks.map((tick, index) => <span key={index}>{tick}</span>)}
      </div>
      <span className={FIGURE_WIDTH} />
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
      {axis && <ChartAxis ticks={[formatValue(axis.start), formatValue(axis.end)]} />}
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
  if (!point.onSelect) return <span role="img" aria-label={description} className={dotClass} style={placement} />
  return (
    <button
      type="button"
      aria-label={description}
      onClick={point.onSelect}
      className={cn(dotClass, "cursor-pointer hover:bg-ink")}
      style={placement}
    />
  )
}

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

function trendScale(pointCount: number, knownValues: number[]) {
  const lowest = Math.min(...knownValues)
  const highest = Math.max(...knownValues)
  const drawableWidth = TREND_WIDTH - 2 * TREND_INSET
  const drawableHeight = TREND_HEIGHT - 2 * TREND_INSET
  const x = (index: number) => (pointCount <= 1 ? TREND_WIDTH / 2 : TREND_INSET + (index / (pointCount - 1)) * drawableWidth)
  const y = (value: number) => (highest === lowest ? TREND_HEIGHT / 2 : TREND_INSET + ((highest - value) / (highest - lowest)) * drawableHeight)
  return { x, y }
}
