// What a parent reads of an ended subagent.
import type { InjectedContext } from "../contract";
import type { Subagent } from "./types";

/** About 1,500 tokens: the findings, while several reports still leave the parent's context small. */
const SHOWN_REPORT_CHARACTERS = 6_000;

/** The text for the parent's agent, with a line for its user. */
export function reportMessage(subagent: Subagent, report: string): Pick<InjectedContext, "text" | "summary" | "outcome"> {
  const name = `Subagent "${subagent.title.replaceAll(/\s+/g, " ")}"`;
  switch (subagent.state) {
    case "completed":
      return { text: `${name} (${subagent.model}) reported:\n\n${shownReport(report, subagent)}`, summary: `${name} reported`, outcome: "success" };
    case "cancelled":
      return { text: `${name} was cancelled and gives no report.`, summary: `${name} was cancelled`, outcome: "warning" };
    default:
      return { text: `${name} failed and gives no report: ${subagent.error}`, summary: `${name} failed`, outcome: "error" };
  }
}

function shownReport(report: string, { reportPath }: Subagent): string {
  if (report.length <= SHOWN_REPORT_CHARACTERS) return report;
  const lastLineEnd = report.lastIndexOf("\n", SHOWN_REPORT_CHARACTERS);
  const end = lastLineEnd > 0 ? lastLineEnd : SHOWN_REPORT_CHARACTERS;
  return `${report.slice(0, end)}\n\n[Cut here. The whole report: ${reportPath}]`;
}
