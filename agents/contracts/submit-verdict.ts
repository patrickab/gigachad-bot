/** What a reviewer ends its review with: the findings that decide over the change, its checks of the UI and a report for the user. */
import { arr, bool, int, nullable, obj, oneOf, opt, str, type Static } from "harness-bridge/schema";
import type { AgentContract } from "./contract.ts";

const SUBMIT_VERDICT_SCHEMA = obj({
  findings: arr(
    obj({
      file: str({ minLength: 1, description: "Path relative to the repository root" }),
      line: nullable(int(), { description: "Line in the new version of the file, null when no single line applies" }),
      severity: oneOf(["blocker", "major", "minor"], {
        description: "blocker: breaks the task or the build. major: a real bug or a missed requirement. Only these reject. minor: everything else; stored, it never rejects",
      }),
      text: str({ minLength: 1, description: "What breaks and why, one or two sentences" }),
      unchanged: opt(bool({ description: "true when this finding is that the file is missing from the change or unchanged: the factory checks it against the change's paths" })),
    }),
    { description: "Every problem found, an empty list when the change is fine" },
  ),
  report: opt(str({ description: "A report for the user in Markdown: only when the review asks for one" })),
  ui_checks: opt(
    arr(
      obj({
        check: str({ minLength: 1, description: "What was exercised in the preview: a UI check the review lists, under its name, or one you chose" }),
        result: oneOf(["passed", "failed", "not_checked"], { description: "passed, failed, or not_checked when it could not be run" }),
        screenshot: opt(str({ description: "Absolute path of the screenshot of a failing check: required when result is failed, a verdict without it is refused" })),
        detail: opt(str({ description: "What was seen, or why it was not checked" })),
      }),
      { description: "The UI checks run in the running preview; they never reject on their own: a failing one also needs a blocker finding" },
    ),
  ),
});

export type SubmitVerdict = Static<typeof SUBMIT_VERDICT_SCHEMA>;

export const SUBMIT_VERDICT: AgentContract<SubmitVerdict> = {
  name: "submit_verdict",
  description: "Hand over the verdict of your review. Call it once you have judged the whole change, as the last thing you do.",
  schema: SUBMIT_VERDICT_SCHEMA,
};
