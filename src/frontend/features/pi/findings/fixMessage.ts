// The message that asks the agent to fix findings, for the user to add how and to send.
// It names only their numbers: the agent reads and settles them in the findings log.
import type { FindingRef } from "@/lib/client"

/** One line per exploration, as a number is only unique within its own. */
export function fixMessage(findings: readonly FindingRef[]): string {
  const numbers = new Map<string, string[]>()
  for (const { exploration, id } of findings) {
    numbers.set(exploration, [...numbers.get(exploration) ?? [], id.replace("finding-", "")])
  }
  return [
    ...[...numbers].map(([exploration, ids]) => `Fix findings [${ids.join(", ")}] of \`${exploration}\`.`),
    "Read each with `memory-store exploration list <exploration> <number>`. Once its fix is merged, close it with `memory-store exploration settle <exploration> <number> --commit <commit> --reason <text>`.",
  ].join("\n")
}
