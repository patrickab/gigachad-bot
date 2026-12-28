/** What a scout or an explainer ends its run with: its report. */
import { obj, str, type Static } from "harness-bridge/schema";
import type { AgentContract } from "./contract.ts";

const SUBMIT_REPORT_SCHEMA = obj({
  report: str({ description: "The whole report, in the form your instructions and brief ask for, a JSON block the brief asks for included; not blank" }),
});

export type SubmitReport = Static<typeof SUBMIT_REPORT_SCHEMA>;

export const SUBMIT_REPORT: AgentContract<SubmitReport> = {
  name: "submit_report",
  description: "Hand over your report. Call it as the last thing you do.",
  schema: SUBMIT_REPORT_SCHEMA,
};
