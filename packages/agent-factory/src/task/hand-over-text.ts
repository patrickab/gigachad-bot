/**
 * What a coder handed over (contract coder-hand-over) as its readers take it from the task's log: the stored value, its
 * text with a heading per filled field, and whether it leaves something open. Pure: no I/O.
 */
import { CODER_DONE, readStored, type CoderDone, type FindingAnswer } from "agent-definitions/contracts";
import type { EntryType } from "./state.ts";
import { isRecord } from "../base/util.ts";

const HAND_OVER_TYPE: EntryType = "factory-hand-over";

/** The hand-over a session entry holds, null for any other entry. */
export function storedHandOver(entry: Record<string, unknown>): CoderDone | null {
  if (entry.type !== "custom" || entry.customType !== HAND_OVER_TYPE || !isRecord(entry.data)) return null;
  return readStored(CODER_DONE, entry.data.value);
}

const isUnsettled = ({ answer }: FindingAnswer): boolean => answer !== "fixed";

export function leavesSomethingOpen({ open_points, unfinished, findings = [] }: CoderDone): boolean {
  return open_points.length > 0 || unfinished !== undefined || findings.some(isUnsettled);
}

/** `items` as a list below `heading`, a later line of an item indented; nothing without items. */
function listed(heading: string, items: readonly string[]): string[] {
  if (items.length === 0) return [];
  return [`**${heading}**\n\n${items.map((item) => `- ${item.trim().replaceAll("\n", "\n  ")}`).join("\n")}`];
}

const ANSWER_WORDS: Record<FindingAnswer["answer"], string> = { fixed: "fixed", rejected: "rejected", left_open: "left open" };

/** The hand-over as Markdown. What is open stands first: a reader that cuts a long text keeps its beginning. */
export function handOverText({ done, changes = [], found = [], answers = [], deviations = [], not_verified = [], open_points, findings = [], unfinished }: CoderDone): string {
  const openFirst = [...findings.filter(isUnsettled), ...findings.filter((finding) => !isUnsettled(finding))];
  return [
    ...listed("Open points", open_points),
    ...listed("Unfinished files", unfinished?.files.map(({ path, state }) => `${path}: ${state}`) ?? []),
    ...listed("Next steps", unfinished?.next_steps ?? []),
    ...listed("Findings", openFirst.map(({ finding, answer, reason }) => `[${finding}] ${ANSWER_WORDS[answer]}: ${reason}`)),
    ...listed("Deviations", deviations.map(({ text, reason }) => `${text}: ${reason}`)),
    ...listed("Not verified", not_verified),
    ...(done.trim() === "" ? [] : [`**Done**\n\n${done.trim()}`]),
    ...listed("Changes", changes),
    ...listed("Found", found),
    ...listed("Answers", answers.map(({ question, answer }) => `${question}: ${answer}`)),
  ].join("\n\n");
}
