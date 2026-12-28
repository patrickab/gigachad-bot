// The analytics page's hand-overs (contract hand-over-figures): per role, how the turns that hand over a result went.
// - The text path (an answer read as JSON) and the tool path are a line each; a path without turns has none
// - A count the stored data cannot tell reads "unknown", never 0
"use client"

import type { ReactNode } from "react"
import type { AgentType, HandOverCounts } from "agent-factory/answers"
import type { FactoryInsights } from "@/lib/domain/factoryAnswers"
import { presentEntries } from "./InsightCharts"

type HandOverPath = { path: "text" | "tool"; counts: HandOverCounts }
export type RoleHandOvers = { role: AgentType; paths: HandOverPath[] }

const LABEL_CELL = "whitespace-nowrap py-0.5 pr-1.5 text-left font-normal"
const FIGURE_CELL = "whitespace-nowrap px-1 py-0.5 text-right"

const COUNT_COLUMNS: { key: keyof HandOverCounts; hint: string }[] = [
  { key: "expected", hint: "Turns that required or allowed a hand-over" },
  { key: "accepted", hint: "Hand-overs that were accepted" },
  { key: "missing", hint: "Turns that ended without their required hand-over, before it was asked for again" },
  { key: "malformed", hint: "Hand-overs that did not fit the schema" },
  { key: "refused", hint: "Hand-overs that fitted the schema but failed a check or could not be applied" },
  { key: "failed", hint: "Turns that ended without a usable hand-over although one was required" },
]

/** The roles with recorded hand-overs, each with the paths it used; empty for an answer without `handOvers`. */
export function recordedHandOvers(handOvers: FactoryInsights["handOvers"]): RoleHandOvers[] {
  return presentEntries(handOvers ?? {})
    .map(([role, { text, tool }]) => ({ role, paths: [...pathOf("text", text), ...pathOf("tool", tool)] }))
    .filter(({ paths }) => paths.length > 0)
}

function pathOf(path: HandOverPath["path"], counts: HandOverCounts | null): HandOverPath[] {
  return counts === null ? [] : [{ path, counts }]
}

export function HandOverTable({ roles }: { roles: RoleHandOvers[] }): ReactNode {
  return (
    <div className="overflow-x-auto">
      <table aria-label="Hand-overs" className="border-collapse text-[12px]">
        <thead className="text-[10px] text-ink-faint">
          <tr>
            <th scope="col" className={LABEL_CELL}>role</th>
            {COUNT_COLUMNS.map(({ key, hint }) => (
              <th key={key} scope="col" title={hint} className={`${FIGURE_CELL} font-normal`}>{key}</th>
            ))}
          </tr>
        </thead>
        {roles.map(({ role, paths }) => (
          <tbody key={role} aria-label={role}>
            <tr>
              <th scope="rowgroup" colSpan={COUNT_COLUMNS.length + 1} className={LABEL_CELL}>{role}</th>
            </tr>
            {paths.map(({ path, counts }) => (
              <tr key={path}>
                <th scope="row" className={`${LABEL_CELL} pl-2 text-[10px] text-ink-faint`}>{path}</th>
                {COUNT_COLUMNS.map(({ key }) => <CountCell key={key} count={counts[key]} />)}
              </tr>
            ))}
          </tbody>
        ))}
      </table>
    </div>
  )
}

function CountCell({ count }: { count: number | null }) {
  if (count === null) return <td className={`${FIGURE_CELL} text-[10px] text-ink-faint`}>unknown</td>
  return <td className={`${FIGURE_CELL} font-mono tabular-nums`}>{count}</td>
}
