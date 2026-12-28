// The severities of review findings: their names, their rank, which of them reject, and reading a recorded or received name.

/** Most severe first. */
export const SEVERITIES = ["blocker", "major", "minor"] as const

export type Severity = (typeof SEVERITIES)[number]

export const SEVERITY_NAMES: Record<Severity, string> = { blocker: "Blocker", major: "Major", minor: "Minor" }

export const isRejecting = (severity: Severity): boolean => severity !== "minor"

/** The severity a name stands for, null for a name that is none. */
export function readSeverity(name: unknown): Severity | null {
  return SEVERITIES.find((severity) => severity === name) ?? null
}

/** How many findings of a severity, e.g. "2 blockers", "2 major". */
export const severityCountLabel = (severity: Severity, count: number): string =>
  `${count} ${severity === "blocker" && count !== 1 ? "blockers" : severity}`
