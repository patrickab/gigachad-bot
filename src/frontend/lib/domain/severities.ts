// The severities of review findings: their names, their rank, which of them reject, and reading a recorded or received name.

/** Most severe first. */
export const SEVERITIES = ["critical", "high", "medium"] as const

export type Severity = (typeof SEVERITIES)[number]

export const SEVERITY_NAMES: Record<Severity, string> = { critical: "Critical", high: "High", medium: "Medium" }

export const isRejecting = (severity: Severity): boolean => severity !== "medium"

/** The names that recorded cards and the answers of an older factory release still hold. */
const OLDER_NAMES: ReadonlyMap<unknown, Severity> = new Map([["blocker", "critical"], ["major", "high"], ["minor", "medium"]])

/** The severity a name stands for, an older one included; null for a name that is none. */
export function readSeverity(name: unknown): Severity | null {
  return SEVERITIES.find((severity) => severity === name) ?? OLDER_NAMES.get(name) ?? null
}

/** The findings of an answer, which an older factory release may have sent, under today's names; an unknown name stays as it is. */
export function withReadSeverities<Finding extends { severity: Severity }>(findings: readonly Finding[]): Finding[] {
  return findings.map((finding) => ({ ...finding, severity: readSeverity(finding.severity) ?? finding.severity }))
}

/** How many findings of a severity, e.g. "2 critical". */
export const severityCountLabel = (severity: Severity, count: number): string => `${count} ${severity}`
