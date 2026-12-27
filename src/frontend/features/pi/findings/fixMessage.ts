// The message that asks the agent to fix findings of the findings overview, for the user to add how and to send.
// - Only their numbers: the agent reads the findings from the log and settles them there, so nobody keeps the list by hand
import type { FindingRef } from "@/lib/client"

/** One message for all `findings`, one line per exploration, as a number is only unique within its own. */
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
