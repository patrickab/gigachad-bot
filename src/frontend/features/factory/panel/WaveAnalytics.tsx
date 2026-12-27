// The factory's analytics page: its `insights` answer for all waves or one.
// - All waves open with what stands out (./InsightSummary); every chart below it is collapsed under "Details", drawn when opened.
//   One wave, or an answer without a summary (an older factory release), shows its charts at once
// - A wave named there becomes the scope, also one the session's own list does not hold
// - Every figure is the answer's: this file only formats and maps it onto chart rows (./InsightCharts, contract insights-ui)
// - Per-role figures come as a partial record by role: views list the present roles in the answer's key order
// - Outliers become their role row's `ChartPoint`s, so box mode draws them; each opens its agent page (./agentWindow),
//   inert without a window host. The answer names an outlier by handle only, so it shows its wave tag and handle
// - Every null reads "unknown" here, "not recorded" in the context, runtime and blocker views; never 0
// - A failed call or a rejected answer is one problem line with its text
// - "Where the time went": wall time by role for all waves, the wave's agents as swimlanes (./InsightSwimlanes) for one;
//   the runtime breakdown and parallelism (./InsightRuntime) beside either
// - "Standstills" (./InsightStandstills): how long waves stood still, by plan, week and cause
// - Context cost (./InsightContext) under the money, blockers and the error log (./InsightBlockers) in their own section,
//   specifications (./InsightSpecifications) for all waves only; the views compute nothing
// - "Hand-overs" (./InsightHandOvers): its own section, since some roles there have no row in the table of roles; absent without any
// - Per task: the answer's task box, bars at its median (the answer gives no mean)
// - A scope with waves before the run facts notes the coverage (`facts`)
// - One wave selected: its per-agent `waves.table` (./waveAnalytics) stays as a collapsed drill-down, loaded when opened
"use client"

import { useEffect, useState, type KeyboardEvent, type ReactNode } from "react"
import type { AgentType, FiveNumbers, InsightOutlier, RoleInsight, RoleSum, WaveTable } from "agent-factory/answers"
import { ErrorText } from "@/components/ui/ErrorText"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { callFactory } from "@/lib/client"
import { parseFactoryAnswer, type FactoryInsights } from "@/lib/domain/factoryAnswers"
import { useAgentWindow, type OpenAgentWindow } from "./agentWindow"
import {
  DistributionChart, formatShare, presentEntries, StackedBarChart, type ChartPoint, type ChartRow, type StackedRow,
} from "./InsightCharts"
import { BlockerViews, ErrorLogView } from "./InsightBlockers"
import { ContextViews } from "./InsightContext"
import { HandOverTable, recordedHandOvers } from "./InsightHandOvers"
import { RuntimeViews } from "./InsightRuntime"
import { SpecificationsTable } from "./InsightSpecifications"
import { StandstillViews } from "./InsightStandstills"
import { SummaryViews, type OpenWave } from "./InsightSummary"
import { InsightSwimlanes } from "./InsightSwimlanes"
import { formatCost, formatDuration, formatTokens } from "@/lib/domain/factory"
import { nextWaveSort, roleSumCellText, sortedWaveRows, waveCellText, waveColumns, type WaveSort } from "./waveAnalytics"
import { describeError } from "@/lib/utils"

const UNKNOWN = "unknown"
const ALL_WAVES = ""
const CELL = "whitespace-nowrap px-1.5 py-0.5 text-left"
const FIGURE_CELL = "whitespace-nowrap px-1.5 py-0.5 text-right font-mono tabular-nums"
const SECTION_TITLE = "font-sans text-[12px] text-ink"
const NOTE = "font-sans text-[9px] text-ink-faint"

type Wave = { id: string; tag: string }
type Read<T> = { value: T } | { problem: string } | null
type Formatter = (value: number) => string
type RoleEntry = [AgentType, RoleInsight]

function known(value: number | null, format: Formatter): string {
  return value === null ? UNKNOWN : format(value)
}

/** Calls `load` for `key`; a result of an older key never shows. `load` must be a stable (module-level) function. */
function useFactoryRead<T>(key: string, load: (key: string) => Promise<T>): Read<T> {
  const [result, setResult] = useState<{ key: string; read: Read<T> }>({ key, read: null })
  useEffect(() => {
    let isCurrent = true
    load(key).then(
      (value) => { if (isCurrent) setResult({ key, read: { value } }) },
      (error: unknown) => { if (isCurrent) setResult({ key, read: { problem: describeError(error) } }) },
    )
    return () => { isCurrent = false }
  }, [key, load])
  return result.key === key ? result.read : null
}

async function loadInsights(wave: string): Promise<FactoryInsights> {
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
  /** The last wave opened from the summary: other sessions' waves are not in `waves`. */
  const [openedWave, setOpenedWave] = useState<Wave | null>(null)
  const listed = openedWave && !waves.some((wave) => wave.id === openedWave.id) ? [...waves, openedWave] : waves
  const selectedWave = listed.find((wave) => wave.id === scope)
  const openWave: OpenWave = (wave) => {
    setOpenedWave(wave)
    setScope(wave.id)
  }
  const scopeOptions = [{ value: ALL_WAVES, label: "All waves" }, ...listed.map((wave) => ({ value: wave.id, label: wave.tag }))]

  return (
    <div className="flex flex-col gap-3 font-sans text-[12px] text-ink-muted">
      <div className="flex flex-wrap items-center gap-2 text-[10px]">
        <span aria-hidden>Scope</span>
        <div className="w-48">
          <StyledSelect ariaLabel="Scope" value={scope} onChange={setScope} options={scopeOptions} />
        </div>
        {scope !== ALL_WAVES && (
          <button type="button" onClick={() => setScope(ALL_WAVES)} className="whitespace-nowrap rounded px-1 text-ink-muted hover:bg-hover hover:text-ink">
            Back to all waves
          </button>
        )}
      </div>
      <ReadState read={read}>{(answer) => <Insights answer={answer} onOpenWave={openWave} />}</ReadState>
      {selectedWave && <WaveDrillDown key={selectedWave.id} wave={selectedWave} />}
    </div>
  )
}

function Insights({ answer, onOpenWave }: { answer: FactoryInsights; onOpenWave: OpenWave }) {
  if (!answer.summary) return <InsightDetails answer={answer} />
  return (
    <>
      <SummaryViews summary={answer.summary} at={answer.at} onOpenWave={onOpenWave} />
      <Drawer title="Details">
        <div className="flex flex-col gap-3 pt-2"><InsightDetails answer={answer} /></div>
      </Drawer>
    </>
  )
}

function InsightDetails({ answer }: { answer: FactoryInsights }) {
  const openAgentWindow = useAgentWindow()
  const isAllWaves = answer.scope.kind === "all"
  const roles = presentEntries(answer.roles)
  const handOvers = recordedHandOvers(answer.handOvers)
  const hasOutliers = roles.some(([, role]) => role.outliers.length > 0)
  return (
    <>
      <Headline answer={answer} />
      <FactsCoverage facts={answer.facts} waves={answer.waves} />
      <Section title="Where the money went">
        <DistributionChart title="Cost by role" rows={costRows(roles)} formatValue={formatCost} />
        <StackedBarChart title="Tokens by kind" rows={tokenKindRows(roles)} formatValue={formatTokens} />
        <DistributionChart title="Output tokens by role" rows={outputRows(roles, openAgentWindow)} formatValue={formatTokens} />
        <RoleTable roles={roles} />
        <ContextViews context={answer.context} toolInput={answer.toolInput} overhead={answer.overhead} isAllWaves={isAllWaves} />
      </Section>
      {handOvers.length > 0 && (
        <Section title="Hand-overs">
          <HandOverTable roles={handOvers} />
        </Section>
      )}
      <Section title="Where the time went">
        {isAllWaves
          ? <DistributionChart title="Wall time by role" rows={wallRows(roles, openAgentWindow)} formatValue={formatDuration} />
          : <InsightSwimlanes lanes={answer.lanes ?? []} openAgentWindow={openAgentWindow} />}
        <RuntimeViews runtime={answer.runtime.total} parallelism={answer.parallelism} isAllWaves={isAllWaves} />
      </Section>
      <Section title="Standstills">
        <StandstillViews standstills={answer.standstills} />
      </Section>
      <Section title={`Per task · ${answer.totals.tasks} tasks`}>
        <DistributionChart title="Duration per task" rows={[perTaskRow(answer.taskBox.durationMs)]} formatValue={formatDuration} />
        <DistributionChart title="Cost per task" rows={[perTaskRow(answer.taskBox.cost)]} formatValue={formatCost} />
        <p className={NOTE}>Bars show the median.</p>
      </Section>
      <Section title="What held it up">
        <BlockerViews failures={answer.failures} waiting={answer.waiting} openAgentWindow={openAgentWindow} />
        <ErrorLogView errors={answer.errors} openAgentWindow={openAgentWindow} />
      </Section>
      {isAllWaves && (answer.specifications?.length ?? 0) > 0 && (
        <Section title="Specifications">
          <SpecificationsTable specifications={answer.specifications} />
        </Section>
      )}
      {hasOutliers && <Outliers roles={roles} openAgentWindow={openAgentWindow} />}
      <p className={NOTE}>{answer.estimated}</p>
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

/** The note when some waves of the scope predate the run facts (launch context, runtime, errors). */
function FactsCoverage({ facts, waves }: { facts: FactoryInsights["facts"]; waves: number }) {
  if (facts.uncovered.length === 0) return null
  return <p className={NOTE}>Launch context, runtime and error figures cover {facts.covered.length} of {waves} waves.</p>
}

function Headline({ answer }: { answer: FactoryInsights }) {
  const { totals, taskBox } = answer
  return (
    <section aria-label="Headline" className="flex flex-col gap-1">
      <div className="flex flex-wrap gap-4">
        <Figure label="Cost" value={known(totals.cost, formatCost)} isLarge />
        <Figure label="Runtime" value={known(totals.wallMs, formatDuration)} isLarge />
      </div>
      <div className="flex flex-wrap gap-4">
        <Figure label="Duration per task, median" value={known(taskBox.durationMs?.median ?? null, formatDuration)} />
        <Figure label="Cost per task, median" value={known(taskBox.cost?.median ?? null, formatCost)} />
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

/** An outlier's name in charts and lists: the answer names it by handle only. */
const outlierLabel = (outlier: InsightOutlier): string => `${outlier.tag} ${outlier.agent}`

function outlierPoints(role: RoleInsight, metric: InsightOutlier["metric"], openAgentWindow: OpenAgentWindow | null): ChartPoint[] {
  return role.outliers
    .filter((outlier) => outlier.metric === metric)
    .map((outlier) => ({
      key: `${metric}:${outlier.agent}`,
      label: outlierLabel(outlier),
      value: outlier.value,
      onSelect: openAgentWindow ? () => openAgentWindow(outlier.agent) : undefined,
    }))
}

function costRows(roles: RoleEntry[]): ChartRow[] {
  return roles.map(([name, role]) => ({ key: name, label: name, value: role.cost, distribution: role.box.cost }))
}

function outputRows(roles: RoleEntry[], openAgentWindow: OpenAgentWindow | null): ChartRow[] {
  return roles.map(([name, role]) => ({
    key: name,
    label: name,
    value: role.output.total,
    distribution: role.box.output,
    outliers: outlierPoints(role, "output", openAgentWindow),
  }))
}

function wallRows(roles: RoleEntry[], openAgentWindow: OpenAgentWindow | null): ChartRow[] {
  return roles.map(([name, role]) => ({
    key: name,
    label: name,
    value: role.wallMs.sum,
    distribution: role.box.wallMs,
    outliers: outlierPoints(role, "wallMs", openAgentWindow),
  }))
}

/** The answer gives tokens, not dollars, by kind; `reasoning` is part of `output`, so it is left out of the stack. */
function tokenKindRows(roles: RoleEntry[]): StackedRow[] {
  return roles.map(([name, { tokensByKind }]) => ({
    key: name,
    label: name,
    segments: [
      { key: "uncached", label: "uncached input", value: tokensByKind.uncached },
      { key: "cacheRead", label: "cache read", value: tokensByKind.cacheRead },
      { key: "cacheWrite", label: "cache write", value: tokensByKind.cacheWrite },
      { key: "output", label: "output", value: tokensByKind.output },
    ],
  }))
}

function perTaskRow(box: FiveNumbers | null): ChartRow {
  return { key: "tasks", label: "tasks", value: box?.median ?? null, distribution: box }
}

function RoleTable({ roles }: { roles: RoleEntry[] }) {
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
          {roles.map(([name, role]) => (
            <tr key={name}>
              <td className={CELL}>{name}</td>
              <td className={FIGURE_CELL}>{role.agents}</td>
              <td className={FIGURE_CELL}>{known(role.cost, formatCost)}</td>
              <td className={FIGURE_CELL}>{known(role.wallMs.sum, formatDuration)}</td>
              <td className={FIGURE_CELL}>{known(role.wallMs.median, formatDuration)}</td>
              <td className={FIGURE_CELL}>{role.turns}</td>
              <td className={FIGURE_CELL}>{role.failedCalls}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

const METRIC_LABELS: Record<InsightOutlier["metric"], { label: string; format: Formatter }> = {
  wallMs: { label: "wall", format: formatDuration },
  output: { label: "output", format: formatTokens },
}

function Outliers({ roles, openAgentWindow }: { roles: RoleEntry[]; openAgentWindow: OpenAgentWindow | null }) {
  const rolesWithOutliers = roles.filter(([, role]) => role.outliers.length > 0)
  return (
    <Section title="Outliers">
      {rolesWithOutliers.map(([name, role]) => (
        <div key={name} className="flex flex-col gap-0.5">
          <span className="text-[10px] text-ink-faint">{name}</span>
          <ul className="flex flex-col border-l border-divider pl-2">
            {role.outliers.map((outlier) => (
              <li key={`${outlier.metric}:${outlier.agent}`}>
                <OutlierLine outlier={outlier} openAgentWindow={openAgentWindow} />
              </li>
            ))}
          </ul>
        </div>
      ))}
    </Section>
  )
}

function OutlierLine({ outlier, openAgentWindow }: { outlier: InsightOutlier; openAgentWindow: OpenAgentWindow | null }) {
  const { label, format } = METRIC_LABELS[outlier.metric]
  const content = (
    <>
      <span className="text-ink">{outlier.tag}</span>
      <span className="text-[10px] text-ink-faint"> {outlier.agent} · {label} </span>
      <span className="font-mono tabular-nums text-ink">{format(outlier.value)}</span>
      <span className="text-[10px] text-ink-faint"> vs median </span>
      <span className="font-mono tabular-nums">{format(outlier.roleMedian)}</span>
    </>
  )
  if (!openAgentWindow) return <span>{content}</span>
  return (
    <button type="button" onClick={() => openAgentWindow(outlier.agent)} className="rounded px-1 text-left hover:bg-hover">
      {content}
    </button>
  )
}

/** A closed section whose content mounts once opened. */
function Drawer({ title, children }: { title: string; children: ReactNode }) {
  const [isOpen, setOpen] = useState(false)
  return (
    <details onToggle={(event) => setOpen(event.currentTarget.open)} className="flex flex-col gap-1">
      <summary className={`${SECTION_TITLE} cursor-pointer`}>{title}</summary>
      {isOpen && children}
    </details>
  )
}

function WaveDrillDown({ wave }: { wave: Wave }) {
  return <Drawer title={`Agents of ${wave.tag}`}><WaveTableRead wave={wave} /></Drawer>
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
                className: "cursor-pointer hover:bg-hover",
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
