// Usage dashboard of the navigation chrome: tokens and cost of every harness's sessions on every host of the network.
// - The backend sums and sorts everything (`src/lib/model_access/usage_report.py`); this only shows it
// - A failed load keeps the last report on screen below the error
// - The figures follow ompweb's dashboard (MIT, Copyright (c) 2026 agegr)
"use client"


import { useCallback, useEffect, useRef, useState, type PointerEvent } from "react"
import { BarChart3, Loader2, RefreshCw } from "lucide-react"
import { DataTable, type DataTableColumn } from "@/components/ui/DataTable"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { Meter } from "@/components/ui/Meter"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { ViewSwitch } from "@/components/ui/ViewSwitch"
import { fetchUsageReport } from "@/lib/client"
import type { UsageBreakdownView, UsageGranularity, UsageMetricView, UsageReport, UsageTimeRange } from "@/lib/domain/usageReport"
import { cn, describeError } from "@/lib/utils"

const TIME_RANGES: { value: UsageTimeRange; label: string }[] = [
  { value: "today", label: "Today" },
  { value: "7d", label: "Last 7 days" },
  { value: "30d", label: "Last 30 days" },
  { value: "90d", label: "Last 90 days" },
  { value: "month", label: "This month" },
  { value: "all", label: "All time" },
]
const GRANULARITIES = [["daily", "Daily"], ["monthly", "Monthly"]] as const
const METRICS = [["cost", "Cost"], ["tokens", "Tokens"]] as const
const BREAKDOWNS = [["model", "Model"], ["day", "Day"], ["project", "Project"]] as const
/** A block of the dashboard: an inset surface on the window, like the answer on a turn card. */
const SECTION_CLASS = "rounded-lg bg-surface px-4 py-4"
const HEADING_CLASS = "text-xs font-medium text-ink"

function formatTokens(count: number): string {
  if (count < 1000) return count.toLocaleString("en-US")
  if (count < 1_000_000) return `${(count / 1000).toFixed(1)}K`
  if (count < 1_000_000_000) return `${(count / 1_000_000).toFixed(2)}M`
  return `${(count / 1_000_000_000).toFixed(2)}B`
}

function formatCost(amount: number): string {
  const digits = amount > 0 && amount < 0.01 ? 3 : 2
  return `$${amount.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits })}`
}

const formatShare = (share: number) => `${share.toFixed(1)}%`

/** Rows of name, cost, share and tokens, each over a meter of its share. */
function ShareList({ title, rows }: {
  title: string
  rows: { key: string; name: string; note?: string; cost: number; tokens: number; share: number }[]
}) {
  return (
    <section aria-label={title} className="min-w-0 flex-1 basis-80">
      <h3 className={HEADING_CLASS}>{title}</h3>
      <ul className="mt-2 space-y-2">
        {rows.map(({ key, name, note, cost, tokens, share }) => (
          <li key={key} className="text-xs">
            <div className="mb-1 flex items-baseline gap-2 tabular-nums">
              <span className="min-w-0 flex-1 truncate text-ink-muted">{name}{note && <span className="text-ink-subtle"> {note}</span>}</span>
              <span className="text-ink">{formatCost(cost)}</span>
              <span className="w-12 text-right text-ink-subtle">{formatShare(share)}</span>
              <span className="w-16 text-right text-ink-subtle">{formatTokens(tokens)}</span>
            </div>
            <Meter percent={share} />
          </li>
        ))}
      </ul>
    </section>
  )
}

function Figure({ label, value, detail }: { label: string; value: string; detail: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs text-ink-subtle">{label}</dt>
      <dd className="mt-0.5 text-sm font-medium tabular-nums text-ink">{value}</dd>
      <dd className="text-[11px] text-ink-subtle">{detail}</dd>
    </div>
  )
}

/** Cost or tokens over time. The point under the pointer is read out in the heading row, by provider. */
function UsageChart({ points, granularity }: { points: UsageReport["timeSeries"]; granularity: UsageGranularity }) {
  const [metric, setMetric] = useState<UsageMetricView>("cost")
  const [hovered, setHovered] = useState<number | null>(null)
  const format = metric === "cost" ? formatCost : formatTokens
  const valueOf = (point: UsageReport["timeSeries"][number]) => metric === "cost" ? point.totalCost : point.totalTokens
  const max = Math.max(...points.map(valueOf), metric === "cost" ? 0.01 : 1)
  // Percent of the plot; a single point is drawn as a level line
  const coords = points.map((point, index) => ({ x: points.length > 1 ? index / (points.length - 1) * 100 : 50, y: 100 - valueOf(point) / max * 100 }))
  const line = coords.length === 1
    ? `M 0 ${coords[0].y} H 100`
    : coords.map(({ x, y }, index) => {
        if (index === 0) return `M ${x} ${y}`
        const middle = (coords[index - 1].x + x) / 2
        return `C ${middle} ${coords[index - 1].y}, ${middle} ${y}, ${x} ${y}`
      }).join(" ")
  const labels = [...new Set([0, 1 / 3, 2 / 3, 1].map((part) => Math.round(part * (points.length - 1))))]
  const active = hovered === null ? undefined : points[hovered]
  const activeCoords = hovered === null ? undefined : coords[hovered]

  const follow = (event: PointerEvent<HTMLDivElement>) => {
    const { left, width } = event.currentTarget.getBoundingClientRect()
    const position = Math.round((event.clientX - left) / width * (points.length - 1))
    setHovered(Math.min(points.length - 1, Math.max(0, position)))
  }

  return (
    <section aria-label="Usage over time" className={SECTION_CLASS}>
      <div className="flex h-6 items-center gap-3">
        <h3 className={cn(HEADING_CLASS, "shrink-0")}>{granularity === "monthly" ? "Monthly" : "Daily"} {metric}</h3>
        <p className="min-w-0 flex-1 truncate text-right text-[11px] tabular-nums text-ink-subtle">
          {active && <>
            {active.label} <span className="text-ink">{format(valueOf(active))}</span>
            {Object.entries(active.byProvider)
              .map(([provider, sums]) => ({ provider, value: metric === "cost" ? sums.cost : sums.tokens }))
              .filter(({ value }) => value > 0)
              .sort((a, b) => b.value - a.value)
              .map(({ provider, value }) => <span key={provider} className="text-ink-subtle"> · {provider} {format(value)}</span>)}
          </>}
        </p>
        <ViewSwitch label="Chart" value={metric} onChange={setMetric} options={METRICS} />
      </div>
      <div className="mt-3 flex gap-2 text-[10px] tabular-nums text-ink-subtle">
        <div aria-hidden className="flex h-40 w-14 shrink-0 flex-col justify-between text-right leading-none">
          <span>{format(max)}</span><span>{format(max / 2)}</span><span>{format(0)}</span>
        </div>
        <div className="min-w-0 flex-1">
          <div className="relative h-40 cursor-crosshair" onPointerMove={follow} onPointerDown={follow} onPointerLeave={() => setHovered(null)}>
            <svg aria-hidden viewBox="0 0 100 100" preserveAspectRatio="none" className="absolute inset-0 h-full w-full overflow-visible">
              {[0, 50, 100].map((y) => <path key={y} d={`M 0 ${y} H 100`} stroke="var(--chart-grid)" vectorEffect="non-scaling-stroke" />)}
              <path d={`${line} L 100 100 L 0 100 Z`} fill="var(--hover-overlay)" />
              <path d={line} fill="none" stroke="var(--ink-subtle)" strokeWidth="1.5" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
            </svg>
            {activeCoords && <>
              <span className="pointer-events-none absolute inset-y-0 w-px bg-divider-strong" style={{ left: `${activeCoords.x}%` }} />
              <span className="pointer-events-none absolute h-1.5 w-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-ink" style={{ left: `${activeCoords.x}%`, top: `${activeCoords.y}%` }} />
            </>}
          </div>
          <div aria-hidden className="mt-2 flex justify-between">{labels.map((index) => <span key={index}>{points[index].label}</span>)}</div>
        </div>
      </div>
    </section>
  )
}

const SUM_COLUMNS: DataTableColumn[] = [
  { key: "cost", label: "Cost", render: (value) => formatCost(value as number) },
  { key: "share", label: "Share", render: (value) => formatShare(value as number) },
  { key: "tokens", label: "Tokens", render: (value) => formatTokens(value as number) },
]

function Breakdown({ report }: { report: UsageReport }) {
  const [view, setView] = useState<UsageBreakdownView>("model")
  const { rows, name }: { rows: Record<string, unknown>[]; name: DataTableColumn } = {
    model: { rows: report.modelBreakdown, name: { key: "model", label: "Model", render: (value: unknown, row: Record<string, unknown>) => <>{value as string} <span className="text-ink-subtle">{row.provider as string}</span></> } },
    day: { rows: report.dayBreakdown, name: { key: "date", label: "Day", render: (_: unknown, row: Record<string, unknown>) => row.label as string } },
    project: { rows: report.projectBreakdown, name: { key: "projectName", label: "Project", render: (value: unknown, row: Record<string, unknown>) => <>{value as string} <span className="break-all text-ink-subtle">{row.project as string}</span></> } },
  }[view]
  return (
    <section aria-label="Breakdown" className={SECTION_CLASS}>
      <div className="mb-2 flex items-center justify-between">
        <h3 className={HEADING_CLASS}>Breakdown</h3>
        <ViewSwitch label="Breakdown by" value={view} onChange={setView} options={BREAKDOWNS} />
      </div>
      <DataTable key={view} rows={rows} columns={[name, ...SUM_COLUMNS]} />
    </section>
  )
}

function Report({ report }: { report: UsageReport }) {
  const { summary, timeSeries, providers, hostBreakdown: hosts, scanInfo } = report
  const { costQuality } = summary
  const first = timeSeries[0]?.label
  const last = timeSeries.at(-1)?.label
  const updated = new Date(scanInfo.scannedAt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
  if (!first) return <p className="py-16 text-center text-xs text-ink-subtle">No usage in this time</p>
  return <div className="flex flex-col gap-2 p-2">
    <section aria-label="Total" className={SECTION_CLASS}>
      <p className="text-2xl font-medium tabular-nums text-ink">{formatCost(summary.totalCost)}</p>
      <p className="mt-0.5 text-xs text-ink-subtle">at full API rates, {first === last ? first : `${first} to ${last}`}</p>
      <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-5">
        <Figure label="Processed tokens" value={formatTokens(summary.totalTokens)} detail={`${formatTokens(summary.tokensPerActiveDay)} per active day`} />
        <Figure label="Cached input" value={formatTokens(summary.cacheReadTokens)} detail={`${formatShare(summary.cachePercentage)} of input`} />
        <Figure label="Uncached input" value={formatTokens(summary.inputTokens)} detail={`${formatTokens(summary.cacheWriteTokens)} cache writes`} />
        <Figure label="Output" value={formatTokens(summary.outputTokens)} detail={`${formatTokens(summary.reasoningTokens)} reasoning`} />
        <Figure label="Cache savings" value={formatCost(summary.cacheSavings)} detail={`${summary.totalCost > 0 ? (summary.cacheSavings / summary.totalCost).toFixed(1) : "0.0"}x the cost`} />
      </dl>
    </section>
    <UsageChart points={timeSeries} granularity={report.granularity} />
    <div className={cn(SECTION_CLASS, "flex flex-wrap gap-x-10 gap-y-5")}>
      {hosts.length > 1 && <ShareList title="Hosts" rows={hosts.map((host) => ({ ...host, key: host.host, note: host.isCurrent ? "(current)" : undefined }))} />}
      <ShareList title="Providers" rows={providers.map((provider) => ({ ...provider, key: provider.provider }))} />
    </div>
    <Breakdown report={report} />
    <footer className="space-y-1 px-2 py-1 text-[11px] text-ink-subtle">
      <p>Cost: {formatShare(costQuality.providerReported)} reported by the provider, {formatShare(costQuality.modelPriced)} from model prices, {formatShare(costQuality.unpriced)} without a price</p>
      {hosts.length > 1 && <p>A request kept on several hosts counts once, for the current one</p>}
      <p>{scanInfo.transcriptsScanned.toLocaleString("en-US")} session files, {scanInfo.usageRecordsCount.toLocaleString("en-US")} requests, updated {updated}</p>
    </footer>
  </div>
}

/** Content of the usage window: a fixed header over one scrolling report. */
export function UsageDashboard() {
  const [timeRange, setTimeRange] = useState<UsageTimeRange>("30d")
  const [granularity, setGranularity] = useState<UsageGranularity>("daily")
  const [report, setReport] = useState<UsageReport | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState("")
  const requestRef = useRef<AbortController | null>(null)

  const load = useCallback(async (refresh: boolean) => {
    requestRef.current?.abort()
    const controller = new AbortController()
    requestRef.current = controller
    const { signal } = controller
    setLoading(true)
    setError("")
    try {
      const next = await fetchUsageReport(timeRange, granularity, { refresh, signal })
      if (!signal.aborted) setReport(next)
    } catch (cause) {
      if (!signal.aborted) setError(describeError(cause))
    } finally {
      if (!signal.aborted) setLoading(false)
    }
  }, [timeRange, granularity])

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- loading the report is the effect: it shows its spinner first
    void load(false)
    return () => requestRef.current?.abort()
  }, [load])

  return <>
    <div className="flex flex-wrap items-center gap-2 px-4 pb-1 pt-3">
      <BarChart3 className="h-4 w-4 shrink-0 text-ink" />
      <h2 className="flex-1 text-sm font-medium text-ink">Usage</h2>
      <ViewSwitch label="Chart by" value={granularity} onChange={setGranularity} options={GRANULARITIES} />
      <div className="w-32"><StyledSelect quiet ariaLabel="Time range" value={timeRange} onChange={(range) => setTimeRange(range as UsageTimeRange)} options={TIME_RANGES} /></div>
      <IconButton icon={RefreshCw} label="Refresh usage data" disabled={loading} onClick={() => void load(true)} className={cn(loading && report && "animate-spin motion-reduce:animate-none")} />
    </div>
    {error && <ErrorText className="px-4 pt-3">Could not load usage data: {error}</ErrorText>}
    <div aria-busy={loading} className={cn("min-h-0 flex-1 overflow-y-auto transition-opacity", loading && report && "opacity-60")}>
      {report
        ? <Report report={report} />
        : loading && <div role="status" aria-label="Loading usage" className="flex h-full items-center justify-center"><Loader2 className="h-4 w-4 animate-spin text-ink-subtle motion-reduce:animate-none" /></div>}
    </div>
  </>
}
