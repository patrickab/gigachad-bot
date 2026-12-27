// How findings rank: by impact when reported, by expected gain when an exploration searched for them.
import type { FindingHead, FindingRef, FindingsPanel } from "@/lib/client"

/** Where findings come from: agents that met them while working, or an exploration that searched. */
export type FindingSource = "reported" | "explored"

export interface FindingLevel {
  id: string
  label: string
  /** Its color in the map and on the cards. */
  markClass: string
  inkClass: string
}

/** Every repository keeps the reported ones in one log of this name, each exploration in its own. */
export const sourceOf = ({ exploration }: FindingRef): FindingSource => exploration.endsWith("/reported") ? "reported" : "explored"

const LEVELS: Record<FindingSource, readonly FindingLevel[]> = {
  reported: [
    { id: "critical", label: "Critical", markClass: "bg-danger", inkClass: "text-danger" },
    { id: "high", label: "High", markClass: "bg-warning", inkClass: "text-warning" },
    { id: "medium", label: "Medium", markClass: "bg-ink-faint", inkClass: "text-ink-muted" },
  ],
  explored: [
    { id: "high", label: "High gain", markClass: "bg-ink", inkClass: "text-ink" },
    { id: "medium", label: "Medium gain", markClass: "bg-ink-subtle", inkClass: "text-ink" },
    { id: "small", label: "Small gain", markClass: "bg-ink-faint", inkClass: "text-ink-muted" },
    { id: "unrated", label: "Not rated", markClass: "bg-divider-strong", inkClass: "text-ink-subtle" },
  ],
}

export const levelsOf = (source: FindingSource) => LEVELS[source]

type Ranked = Pick<FindingHead, "impact" | "gain">

export function levelOf(source: FindingSource, { impact, gain }: Ranked): FindingLevel {
  const id = source === "reported" ? impact : gain ?? "unrated"
  return LEVELS[source].find((level) => level.id === id) ?? LEVELS[source][LEVELS[source].length - 1]
}

/** Worth a lot for little work: a serious finding whose recommended solution is small, or a high gain at small complexity. */
export function isQuickWin(source: FindingSource, { impact, gain, complexity, explanation }: Pick<FindingHead, "impact" | "gain" | "complexity" | "explanation">): boolean {
  if (source === "explored") return gain === "high" && complexity === "small"
  return impact !== "medium" && explanation?.solutions[explanation.recommended]?.effort === "small"
}

/** The findings of a source that were read, in the backend's order. */
export function findingsOf(source: FindingSource, { important, medium, explored }: FindingsPanel): FindingHead[] {
  return source === "explored" ? explored.findings ?? [] : [...important.findings ?? [], ...medium.findings ?? []]
}

/** The findings of each category, the largest first. */
export function byCategory(findings: readonly FindingHead[]): [string, FindingHead[]][] {
  const groups = new Map<string, FindingHead[]>()
  for (const finding of findings) groups.set(finding.category, [...groups.get(finding.category) ?? [], finding])
  return [...groups].sort(([, first], [, second]) => second.length - first.length)
}

/** What a finding's content view opens, in one `path`. */
export interface OpenedFinding extends FindingRef {
  repo: string
  /** Why it is closed, "" for an open one: its details do not tell. */
  closedReason: string
}

export const findingPath = (repo: string, { exploration, id, closedReason }: Pick<FindingHead, "exploration" | "id" | "closedReason">) => JSON.stringify([repo, exploration, id, closedReason])

export function parseFindingPath(path: string): OpenedFinding {
  const [repo, exploration, id, closedReason] = JSON.parse(path) as [string, string, string, string]
  return { repo, exploration, id, closedReason }
}
