/**
 * The factory's one home for review findings: gives them their ids, reads recorded ones of any form into `Finding` and
 * writes them as text for agents and as published answers. Pure: no I/O.
 */
import { createHash } from "node:crypto";
import { isRejecting, readSeverity, type Finding, type Severity } from "agent-definitions/contracts";
import type { AnsweredFinding } from "../answers.ts";
import type { HandOverId } from "../agents/hand-over.ts";

/** A finding as releases before the ids recorded it. */
type OlderFinding = { file: string; line: number | null; severity: string; text: string; unchanged?: true };
export type RecordedFinding = Finding | OlderFinding;

/** The severity of what the factory itself keeps or downgrades: it never rejects. */
export const KEPT_SEVERITY: Severity = "medium";

const ID_LENGTH = 8;

function stableId(parts: readonly unknown[]): string {
  return createHash("sha256").update(JSON.stringify(parts)).digest("hex").slice(0, ID_LENGTH);
}

/** The id of the finding at `position` of an accepted verdict: the same one each time the hand-over is accepted. */
export function acceptedFindingId(handOver: HandOverId, position: number): string {
  return stableId([handOver, position]);
}

/** Reads the findings recorded for a review's `round`. An older one gets the same id from every log that holds it. */
export function readFindings(round: number, recorded: readonly RecordedFinding[]): Finding[] {
  return recorded.map((finding, position) => {
    const { file, line } = finding;
    const severity = readSeverity(finding.severity);
    const unchanged = finding.unchanged === true ? { unchanged: finding.unchanged } : {};
    if ("claim" in finding) {
      const { id, claim, failing_scenario, fix } = finding;
      return { id, file, line, severity, claim, failing_scenario, fix, ...unchanged };
    }
    // The recorded name, not the one read: the renaming of severities keeps the id.
    const id = stableId([round, position, file, line, finding.severity, finding.text]);
    return { id, file, line, severity, claim: finding.text, failing_scenario: null, fix: null, ...unchanged };
  });
}

/** Counts by severity as an ended wave's figures recorded them, under today's names. */
export function readSeverityCounts(recorded: Readonly<Record<string, number>>): Record<Severity, number> {
  const counts = Object.entries(recorded).map(([name, count]) => [readSeverity(name), count]);
  return Object.fromEntries(counts) as Record<Severity, number>;
}

/** A finding's content as Markdown; of an older record its text unchanged. */
function contentText({ claim, failing_scenario, fix }: Finding): string {
  const scenarioPart = failing_scenario === null ? [] : [`Failing scenario: ${failing_scenario}`];
  const fixPart = fix === null ? [] : [`Fix: ${fix}`];
  return [claim, ...scenarioPart, ...fixPart].join("\n\n");
}

/** Indents the further lines of `text`, so they stay within the Markdown list item it is written into. */
export function indentedInItem(text: string): string {
  return text.replace(/\n(?=[^\n])/g, "\n  ");
}

/** The whole finding as a Markdown list item with its id, for the agent that fixes it, rules on it or reviews again. */
export function findingText(finding: Finding): string {
  const place = finding.line === null ? finding.file : `${finding.file}:${finding.line}`;
  return `- [${finding.severity}] ${place} (finding ${finding.id}): ${indentedInItem(contentText(finding))}`;
}

/** The findings that reject, each whole. */
export function rejectingText(findings: readonly Finding[]): string {
  return findings.filter(({ severity }) => isRejecting(severity)).map(findingText).join("\n");
}

export function answeredFinding(finding: Finding): AnsweredFinding {
  return { ...finding, text: contentText(finding) };
}

/** A review of a task or wave as published. */
export function answeredReview<Review extends { findings: readonly Finding[] }>(review: Review): Omit<Review, "findings"> & { findings: AnsweredFinding[] } {
  return { ...review, findings: review.findings.map(answeredFinding) };
}
