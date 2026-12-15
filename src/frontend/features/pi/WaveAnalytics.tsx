// The Factory sidebar's Analytics tab: the factory's `insights` answer (contract factory-insights) for all waves or one.
// - Every figure is the answer's: this file only formats and maps it onto chart rows (./InsightCharts, contract insights-ui)
// - Outliers become their role row's `ChartPoint`s, so box mode draws them; each opens its agent window (./agentWindow),
//   inert without a window host
// - Every null reads "unknown", never 0; a failed call or a rejected answer is one problem line with its text
// - "Where the time went": wall time by role for all waves, the wave's agents and gate runs as swimlanes (./InsightSwimlanes)
//   for one; the runtime breakdown and parallelism (./InsightRuntime) beside either, only when the answer carries `metrics`
// - `metrics` (contract factory-insights-metrics) adds context cost (./InsightContext) under the money, blockers and the error
//   log (./InsightBlockers) in their own section, and specifications (./InsightSpecifications) for all waves only; the views
//   compute nothing and render nothing they lack data for (contract insights-metrics-ui)
// - An answer without `metrics` (an older factory) keeps the other views and shows one line in place of the new ones;
//   a scope with unrecorded waves notes the coverage
// - One wave selected: its per-agent `waves.table` (./waveAnalytics) stays as a collapsed drill-down, loaded when opened
"use client"

import { useEffect, useState, type KeyboardEvent, type ReactNode } from "react"
import type { AgentType, RoleSum, WaveTable } from "agent-factory/answers"
import { ErrorText } from "@/components/ui/ErrorText"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { callFactory } from "@/lib/backend/api"
import { parseFactoryAnswer } from "@/lib/domain/factoryAnswers"
import type { InsightsAnswer, InsightsMetrics, InsightsOutlier, InsightsRole } from "@/lib/domain/factoryInsights"
import { useAgentWindow, type OpenAgentWindow } from "./agentWindow"
import { BarChart, DistributionChart, formatShare, TrendChart, type ChartPoint, type ChartRow } from "./InsightCharts"
import { BlockerViews, ErrorLogView } from "./InsightBlockers"
import { ContextViews } from "./InsightContext"
import { RuntimeViews } from "./InsightRuntime"
import { SpecificationsTable } from "./InsightSpecifications"
import { InsightSwimlanes } from "./InsightSwimlanes"
import { formatCost, formatDuration, formatTokens } from "./subagents"
import { nextWaveSort, roleSumCellText, sortedWaveRows, waveCellText, waveColumns, type WaveSort } from "./waveAnalytics"

const UNKNOWN = "unknown"
const ALL_WAVES = ""
const CELL = "whitespace-nowrap px-1.5 py-0.5 text-left"
const FIGURE_CELL = "whitespace-nowrap px-1.5 py-0.5 text-right font-mono tabular-nums"
const SECTION_TITLE = "font-sans text-[12px] text-ink"
const NOTE = "font-sans text-[9px] text-ink-faint"

type Wave = { id: string; tag: string }
type Read<T> = { value: T } | { problem: string } | null
type Formatter = (value: number) => string

const formatRounds: Formatter = (rounds) => rounds.toFixed(1)

function known(value: number | null, format: Formatter): string {
  return value === null ? UNKNOWN : format(value)
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/** Calls `load` for `key`; a result of an older key never shows. `load` must be a stable (module-level) function. */
function useFactoryRead<T>(key: string, load: (key: string) => Promise<T>): Read<T> {
  const [result, setResult] = useState<{ key: string; read: Read<T> }>({ key, read: null })
  useEffect(() => {
    let isCurrent = true
    load(key).then(
      (value) => { if (isCurrent) setResult({ key, read: { value } }) },
      (error: unknown) => { if (isCurrent) setResult({ key, read: { problem: errorText(error) } }) },
    )
    return () => { isCurrent = false }
  }, [key, load])
  return result.key === key ? result.read : null
}

async function loadInsights(wave: string): Promise<InsightsAnswer> {
  const params = wave === ALL_WAVES ? {} : { wave }
  const parsed = parseFactoryAnswer("insights", await callFactory<unknown>("insights", params))
  if (!parsed.ok) throw new Error(parsed.problem)
  return parsed.answer
}

function loadWaveTable(wave: string): Promise<WaveTable> {
  return callFactory<WaveTable>("waves.table", { wave })
}

function ReadState<T>({ read, children }: { read: Read<T>; children: (value: T) => ReactNode }) {
  if (read === null) return <p className="font-sans text-[12px] text-ink-muted">Loading…</p>
  if ("problem" in read) return <ErrorText>{read.problem}</ErrorText>
  return children(read.value)
}

export function WaveAnalytics({ waves }: { waves: Wave[] }): ReactNode {
  const [scope, setScope] = useState(ALL_WAVES)
  const read = useFactoryRead(scope, loadInsights)
  const selectedWave = waves.find((wave) => wave.id === scope)
  const scopeOptions = [{ value: ALL_WAVES, label: "All waves" }, ...waves.map((wave) => ({ value: wave.id, label: wave.tag }))]

  return (
    <div className="flex flex-col gap-3 font-sans text-[12px] text-ink-muted">
      <div className="flex items-center gap-2 text-[10px]">
        <span aria-hidden>Scope</span>
        <div className="w-48">
          <StyledSelect ariaLabel="Scope" value={scope} onChange={setScope} options={scopeOptions} />
        </div>
      </div>
      <ReadState read={read}>{(answer) => <Insights answer={answer} />}</ReadState>
      {selectedWave && <WaveDrillDown key={selectedWave.id} wave={selectedWave} />}
    </div>
  )
}

function Insights({ answer }: { answer: InsightsAnswer }) {
  const openAgentWindow = useAgentWindow()
  const isAllWaves = answer.scope.kind === "all"
  const { metrics } = answer
  const metricsViewProps = metrics && { metrics, isAllWaves, openAgentWindow }
  const hasSpecifications = isAllWaves && (metrics?.specifications.length ?? 0) > 0
  return (
    <>
      <Headline answer={answer} />
      <MetricsCoverage metrics={metrics} />
      <Section title="Where the money went">
        <DistributionChart title="Cost by role" rows={costRows(answer)} formatValue={formatCost} />
        <BarChart title="Cost by token kind" rows={tokenKindRows(answer)} formatValue={formatCost} />
        <DistributionChart title="Output tokens by role" rows={outputRows(answer, openAgentWindow)} formatValue={formatTokens} />
        <RoleTable roles={answer.roles} />
        {metricsViewProps && <ContextViews {...metricsViewProps} />}
      </Section>
      <Section title="Where the time went">
        {isAllWaves
          ? <DistributionChart title="Wall time by role" rows={wallRows(answer, openAgentWindow)} formatValue={formatDuration} />
          : <InsightSwimlanes lanes={answer.lanes} gateLanes={answer.metrics?.gateLanes ?? []} now={answer.at} openAgentWindow={openAgentWindow} />}
        {answer.metrics && <RuntimeViews metrics={answer.metrics} isAllWaves={isAllWaves} openAgentWindow={openAgentWindow} />}
      </Section>
      <Section title={`Per task · ${answer.perTask.tasks} done`}>
        <DistributionChart title="Duration per task" rows={[perTaskRow(answer.perTask.durationMs, answer.perTask.distributions.durationMs)]} formatValue={formatDuration} />
        <DistributionChart title="Cost per task" rows={[perTaskRow(answer.perTask.cost, answer.perTask.distributions.cost)]} formatValue={formatCost} />
      </Section>
      {metricsViewProps && (
        <Section title="What held it up">
          <BlockerViews {...metricsViewProps} />
          <ErrorLogView {...metricsViewProps} />
        </Section>
      )}
      {metricsViewProps && hasSpecifications && (
        <Section title="Specifications">
          <SpecificationsTable {...metricsViewProps} />
        </Section>
      )}
      {answer.outliers.length > 0 && <Outliers answer={answer} openAgentWindow={openAgentWindow} />}
      {isAllWaves && <Trend answer={answer} />}
      {answer.unknownAgents > 0 && (
        <p className={NOTE}>{answer.unknownAgents} agents without figures or cost are left out of sums and distributions.</p>
      )}
    </>
  )
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section aria-label={title} className="flex flex-col gap-2">
      <h3 className={SECTION_TITLE}>{title}</h3>
      <div className="flex flex-col gap-2 border-l border-divider pl-2">{children}</div>
    </section>
  )
}

/** The line in place of the metrics views for an older factory, or the coverage note when some waves are unrecorded. */
function MetricsCoverage({ metrics }: { metrics: InsightsMetrics | undefined }) {
  if (!metrics) return <p className={NOTE}>This factory does not report context, runtime, blocker and specification figures yet.</p>
  const { waves, recorded } = metrics.coverage
  if (recorded === waves) return null
  return <p className={NOTE}>Context, runtime, blocker and specification figures cover {recorded} of {waves} waves.</p>
}

function Headline({ answer }: { answer: InsightsAnswer }) {
  const { totals, perTask } = answer
  return (
    <section aria-label="Headline" className="flex flex-col gap-1">
      <div className="flex flex-wrap gap-4">
        <Figure label="Cost" value={known(totals.cost, formatCost)} isLarge />
        <Figure label="Runtime" value={formatDuration(totals.runtimeMs)} isLarge />
      </div>
      <div className="flex flex-wrap gap-4">
        <Figure label="Duration per task" value={known(perTask.durationMs, formatDuration)} />
        <Figure label="Cost per task" value={known(perTask.cost, formatCost)} />
        <Figure label="Cache share" value={known(totals.cacheShare, formatShare)} />
      </div>
    </section>
  )
}

function Figure({ label, value, isLarge = false }: { label: string; value: string; isLarge?: boolean }) {
  const figureClass = value === UNKNOWN ? "font-sans text-ink-faint" : "font-mono tabular-nums text-ink"
  return (
    <div className="flex flex-col">
      <span className="text-[10px] text-ink-faint">{label}</span>
      <span aria-label={label} className={`${figureClass} ${isLarge ? "text-[15px]" : "text-[12px]"}`}>{value}</span>
    </div>
  )
}

function outlierPoints(answer: InsightsAnswer, role: AgentType, metric: InsightsOutlier["metric"], openAgentWindow: OpenAgentWindow | null): ChartPoint[] {
  return answer.outliers
    .filter((outlier) => outlier.role === role && outlier.metric === metric)
    .map((outlier) => ({
      key: `${metric}:${outlier.id}`,
      label: outlier.name,
      value: outlier.value,
      onSelect: openAgentWindow ? () => openAgentWindow(outlier.id) : undefined,
    }))
}

function costRows(answer: InsightsAnswer): ChartRow[] {
  return answer.roles.map((role) => ({ key: role.role, label: role.role, value: role.cost, distribution: role.distributions.cost }))
}

function outputRows(answer: InsightsAnswer, openAgentWindow: OpenAgentWindow | null): ChartRow[] {
  return answer.roles.map((role) => ({
    key: role.role,
    label: role.role,
    value: role.tokens?.output.total ?? null,
    distribution: role.distributions.output,
    outliers: outlierPoints(answer, role.role, "output", openAgentWindow),
  }))
}

function wallRows(answer: InsightsAnswer, openAgentWindow: OpenAgentWindow | null): ChartRow[] {
  return answer.roles.map((role) => ({
    key: role.role,
    label: role.role,
    value: role.wallMs,
    distribution: role.distributions.wallMs,
    outliers: outlierPoints(answer, role.role, "wallMs", openAgentWindow),
  }))
}

function tokenKindRows({ totals }: InsightsAnswer): ChartRow[] {
  const byKind = totals.costByKind
  return [
    { key: "uncached", label: "uncached input", value: byKind?.uncached ?? null },
    { key: "cacheRead", label: "cache read", value: byKind?.cacheRead ?? null },
    { key: "cacheWrite", label: "cache write", value: byKind?.cacheWrite ?? null },
    { key: "output", label: "output", value: byKind?.output ?? null },
  ]
}

function perTaskRow(mean: number | null, distribution: ChartRow["distribution"]): ChartRow {
  return { key: "tasks", label: "tasks", value: mean, distribution }
}

function RoleTable({ roles }: { roles: InsightsRole[] }) {
  return (
    <div className="overflow-x-auto">
      <table aria-label="Roles" className="border-collapse text-[12px]">
        <thead className="text-[10px] text-ink-faint">
          <tr>
            {["role", "agents", "cost", "wall", "median wall", "turns", "failed calls"].map((label) => (
              <th key={label} scope="col" className={`${CELL} font-normal`}>{label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {roles.map((role) => (
            <tr key={role.role}>
              <td className={CELL}>{role.role}</td>
              <td className={FIGURE_CELL}>{role.agents}</td>
              <td className={FIGURE_CELL}>{known(role.cost, formatCost)}</td>
              <td className={FIGURE_CELL}>{known(role.wallMs, formatDuration)}</td>
              <td className={FIGURE_CELL}>{known(role.medianWallMs, formatDuration)}</td>
              <td className={FIGURE_CELL}>{role.turns}</td>
              <td className={FIGURE_CELL}>{role.failedCalls}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

const METRIC_LABELS: Record<InsightsOutlier["metric"], { label: string; format: Formatter }> = {
  wallMs: { label: "wall", format: formatDuration },
  output: { label: "output", format: formatTokens },
}

function Outliers({ answer, openAgentWindow }: { answer: InsightsAnswer; openAgentWindow: OpenAgentWindow | null }) {
  const rolesWithOutliers = answer.roles.filter((role) => answer.outliers.some((outlier) => outlier.role === role.role))
  return (
    <Section title="Outliers">
      {rolesWithOutliers.map(({ role }) => (
        <div key={role} className="flex flex-col gap-0.5">
          <span className="text-[10px] text-ink-faint">{role}</span>
          <ul className="flex flex-col border-l border-divider pl-2">
            {answer.outliers.filter((outlier) => outlier.role === role).map((outlier) => (
              <li key={`${outlier.metric}:${outlier.id}`}>
                <OutlierLine outlier={outlier} openAgentWindow={openAgentWindow} />
              </li>
            ))}
          </ul>
        </div>
      ))}
    </Section>
  )
}

function OutlierLine({ outlier, openAgentWindow }: { outlier: InsightsOutlier; openAgentWindow: OpenAgentWindow | null }) {
  const { label, format } = METRIC_LABELS[outlier.metric]
  const content = (
    <>
      <span className="text-ink">{outlier.name}</span>
      <span className="text-[10px] text-ink-faint"> {outlier.tag} · {label} </span>
      <span className="font-mono tabular-nums text-ink">{format(outlier.value)}</span>
      <span className="text-[10px] text-ink-faint"> vs median </span>
      <span className="font-mono tabular-nums">{format(outlier.median)}</span>
    </>
  )
  if (!openAgentWindow) return <span>{content}</span>
  return (
    <button type="button" onClick={() => openAgentWindow(outlier.id)} className="rounded px-1 text-left hover:bg-hover">
      {content}
    </button>
  )
}

function Trend({ answer }: { answer: InsightsAnswer }) {
  const trendPoints = (value: (point: InsightsAnswer["trend"][number]) => number | null) =>
    answer.trend.map((point) => ({ key: point.plan, label: point.plan, value: value(point) }))
  return (
    <Section title="Trend">
      <TrendChart title="Cost per task" points={trendPoints((point) => point.costPerTask)} formatValue={formatCost} />
      <TrendChart title="Duration per task" points={trendPoints((point) => point.durationPerTaskMs)} formatValue={formatDuration} />
      <TrendChart title="Cache share" points={trendPoints((point) => point.cacheShare)} formatValue={formatShare} />
      <TrendChart title="Rounds per task" points={trendPoints((point) => point.roundsPerTask)} formatValue={formatRounds} />
    </Section>
  )
}

function WaveDrillDown({ wave }: { wave: Wave }) {
  const [isOpen, setOpen] = useState(false)
  return (
    <details onToggle={(event) => setOpen(event.currentTarget.open)} className="flex flex-col gap-1">
      <summary className={`${SECTION_TITLE} cursor-pointer`}>Agents of {wave.tag}</summary>
      {isOpen && <WaveTableRead wave={wave} />}
    </details>
  )
}

function WaveTableRead({ wave }: { wave: Wave }) {
  const read = useFactoryRead(wave.id, loadWaveTable)
  return (
    <div className="font-mono text-xs">
      <ReadState read={read}>
        {(table) => (
          <>
            <WaveAgentsTable table={table} />
            <p className="px-1.5 text-ink-faint">{table.estimated}</p>
          </>
        )}
      </ReadState>
    </div>
  )
}

function WaveAgentsTable({ table }: { table: WaveTable }) {
  const openAgentWindow = useAgentWindow()
  const [sort, setSort] = useState<WaveSort>(null)
  const columns = waveColumns(table.rows)
  const rows = sortedWaveRows(table.rows, columns, sort)
  const roleSums = Object.entries(table.byRole) as [AgentType, RoleSum][]

  return (
    <div className="overflow-x-auto">
      <table aria-label={`Agents of ${table.tag}`} className="border-collapse">
        <thead>
          <tr>
            {columns.map((column) => {
              const direction = sort?.key === column.key ? sort.direction : null
              return (
                <th
                  key={column.key}
                  scope="col"
                  aria-sort={direction === null ? undefined : direction === "asc" ? "ascending" : "descending"}
                  onClick={() => setSort((latest) => nextWaveSort(latest, column.key))}
                  className={`${CELL} cursor-pointer select-none font-normal text-ink-faint hover:bg-hover`}
                >
                  {column.label}
                  {direction !== null && (direction === "asc" ? " ▲" : " ▼")}
                </th>
              )
            })}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr
              key={row.id}
              {...(openAgentWindow && {
                tabIndex: 0,
                "aria-label": `Open ${row.id}`,
                onClick: () => openAgentWindow(row.id),
                onKeyDown: (event: KeyboardEvent<HTMLTableRowElement>) => {
                  if (event.key === "Enter") openAgentWindow(row.id)
                },
                className: "cursor-pointer hover:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-faint",
              })}
            >
              {columns.map((column) => <td key={column.key} className={CELL}>{waveCellText(row, column)}</td>)}
            </tr>
          ))}
        </tbody>
        <tfoot className="text-ink-faint">
          {roleSums.map(([role, sum]) => (
            <tr key={role}>
              {columns.map((column) => <td key={column.key} className={CELL}>{roleSumCellText(role, sum, column)}</td>)}
            </tr>
          ))}
        </tfoot>
      </table>
    </div>
  )
}
