// The message that asks the agent to fix findings of the Findings panel, as Markdown for the user to read and send.
// - Each finding carries its exploration and id, by which the agent finds and settles it
import { fenceCode } from "@gigachad/chat-ui"
import type { Explanation, FindingDetails } from "@/lib/client"

type Evidence = FindingDetails["evidence"][number]

/** One message for all `findings`, in their order. */
export function fixMessage(findings: readonly FindingDetails[]): string {
  const request = findings.length === 1 ? "Fix this finding:" : `Fix these ${findings.length} findings:`
  return [request, ...findings.map(findingText)].join("\n\n")
}

function findingText(finding: FindingDetails): string {
  const { number, title, impact, category, exploration, id, problem, evidence, explanation, proposedChange } = finding
  return [
    `## ${number}: ${title}`,
    `${impact} · ${category} · \`${id}\` in \`${exploration}\``,
    problem,
    evidence.length > 0 && `**Evidence**\n\n${evidence.map(evidenceText).join("\n\n")}`,
    explanation && explanationText(explanation),
    proposedChange && `**Proposed change**\n\n${proposedChange}`,
  ].filter(Boolean).join("\n\n")
}

function evidenceText(evidence: Evidence): string {
  if ("file" in evidence) return `\`${evidence.file}:${evidence.line}\``
  return [
    fenceCode("bash", evidence.command),
    evidence.input && `Input:\n\n${fenceCode("", evidence.input)}`,
    evidence.output && `Output:\n\n${fenceCode("", evidence.output)}`,
  ].filter(Boolean).join("\n\n")
}

function explanationText({ problem, impact, solutions, recommended, recommendation }: Explanation): string {
  const solution = solutions[recommended]
  return [
    `**Explanation**\n\n${problem}`,
    `**Impact**\n\n${impact}`,
    `**Recommended solution: ${solution.title}** (${solution.effort} effort)\n\n${solution.description}`,
    recommendation,
  ].join("\n\n")
}
