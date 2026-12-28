/**
 * The factory's one home for review findings: gives them their ids, reads recorded ones of any form into `Finding` and
 * writes them as text for agents, those a reviewer has to settle included, and as published answers. Pure: no I/O.
 */
import { createHash } from "node:crypto";
import { isRejecting, readSeverity, type EarlierFinding, type Finding, type FindingToSettle, type Severity } from "agent-definitions/contracts";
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

/** Whether a ruling closed the finding: no review settles it again. */
const isWaived = ({ ruling }: FindingToSettle): boolean => ruling?.must_fix === false;

/** The earlier findings a review has to settle: all but those a ruling closed. */
export function findingsToSettle(earlier: readonly FindingToSettle[]): Finding[] {
  return earlier.filter((each) => !isWaived(each)).map(({ finding }) => finding);
}

function earlierFindingText({ finding, answer, reason, ruling }: FindingToSettle): string {
  const answerText = answer === null ? "not answered" : `${answer}${reason === null ? "" : `: ${reason}`}`;
  const notes = [`Answer of whoever fixes: ${answerText}`];
  if (ruling !== null) notes.push(`Decision on the dispute: ${ruling.must_fix ? "it has to be fixed" : "closed, nothing to fix"}: ${ruling.reason}`);
  return [findingText(finding), ...notes.map((note) => indentedInItem(`\n${note}`))].join("\n");
}

/** The prompt lines on the earlier findings a review is told of: those it has to settle, then those closed by a ruling. */
export function earlierFindingsSection(earlier: readonly FindingToSettle[]): string[] {
  const toSettle = earlier.filter((each) => !isWaived(each));
  const waived = earlier.filter(isWaived);
  const toSettleLines = [
    "",
    "## Earlier findings to settle",
    "",
    "Say of each one in `earlier` of your verdict, by its id and exactly once, whether it is settled. An answer is a claim: check it in the code, and weigh the reason of a rejected one.",
    "- `is_settled: true` closes it, whatever its answer was: it is fixed, was wrong or no longer applies. One decided to be fixed is settled only by a fix",
    "- `is_settled: false` keeps it open under its id and counts for the verdict by its severity: do not report it again in `findings`",
    "",
    ...toSettle.map(earlierFindingText),
  ];
  const waivedLines = [
    "",
    "## Earlier findings closed by a decision",
    "",
    "These are decided: do not name them in `earlier` and do not report them again.",
    "",
    ...waived.map(earlierFindingText),
  ];
  return [...(toSettle.length === 0 ? [] : toSettleLines), ...(waived.length === 0 ? [] : waivedLines)];
}

/** The findings that reject, each whole; one the reviewer kept open (`earlier`) says why. */
export function rejectingText(findings: readonly Finding[], earlier: readonly EarlierFinding[] = []): string {
  const openReasons = new Map(earlier.filter(({ is_settled }) => !is_settled).map(({ finding, reason }) => [finding, reason]));
  const texts = findings.filter(({ severity }) => isRejecting(severity)).map((finding) => {
    const openReason = openReasons.get(finding.id);
    return openReason === undefined ? findingText(finding) : findingText(finding) + indentedInItem(`\nStill open: ${openReason}`);
  });
  return texts.join("\n");
}

/** What a review found itself: its findings without those carried over, which its `earlier` names. */
export function newFindings({ findings, earlier = [] }: { findings: readonly Finding[]; earlier?: readonly EarlierFinding[] }): Finding[] {
  return findings.filter(({ id }) => !earlier.some(({ finding }) => finding === id));
}

export function answeredFinding(finding: Finding): AnsweredFinding {
  return { ...finding, text: contentText(finding) };
}

/** A review of a task or wave as published. */
export function answeredReview<Review extends { findings: readonly Finding[] }>(review: Review): Omit<Review, "findings"> & { findings: AnsweredFinding[] } {
  return { ...review, findings: review.findings.map(answeredFinding) };
}
