// The severities of review findings: their names, their rank, which of them reject, and reading a recorded name.

/** Most severe first. */
export const SEVERITIES = ["critical", "high", "medium"] as const

export type Severity = (typeof SEVERITIES)[number]

export const SEVERITY_NAMES: Record<Severity, string> = { critical: "Critical", high: "High", medium: "Medium" }

export const isRejecting = (severity: Severity): boolean => severity !== "medium"

/** The former names, which cards recorded in sessions still hold. */
const OLDER_NAMES: ReadonlyMap<unknown, Severity> = new Map([["blocker", "critical"], ["major", "high"], ["minor", "medium"]])

/** The severity a name stands for, a former one included; null for a name that is none. */
export function readSeverity(name: unknown): Severity | null {
  return SEVERITIES.find((severity) => severity === name) ?? OLDER_NAMES.get(name) ?? null
}

/** How many findings of a severity, e.g. "2 critical". */
export const severityCountLabel = (severity: Severity, count: number): string => `${count} ${severity}`
