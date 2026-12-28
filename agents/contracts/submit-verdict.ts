/** What a reviewer ends its review with: the findings that decide over the change, what became of earlier ones, its checks of the UI and a report for the user. */
import { arr, bool, int, nullable, obj, oneOf, opt, str, type Static } from "harness-bridge/schema";
import type { AgentContract } from "./contract.ts";
import { earlierFinding, readSeverity, severity } from "./shapes.ts";

const SUBMIT_VERDICT_SCHEMA = obj({
  findings: arr(
    obj({
      file: str({ minLength: 1, description: "Path relative to the repository root" }),
      line: nullable(int(), { description: "Line in the new version of the file, null when no single line applies" }),
      severity,
      claim: str({ minLength: 1, description: "What is wrong, precise and technical: read by the agent that fixes it and by the next reviewer, and translated for the user" }),
      failing_scenario: opt(
        str({
          description:
            "How it fails, for the agent that fixes it: the executed scenario where there is one, for a structure or efficiency finding its concrete cost, " +
            "for behaviour that fails in the preview the steps you took and what you saw. A finding that rejects is refused without it",
        }),
      ),
      fix: str({
        description:
          "The smallest fix, for the agent that applies it. A blank one is refused. A structure finding names what to use or change: the helper to reuse with its path, " +
          "the abstraction and where it belongs, the module, the split, the better name, or what to remove. For an improvement that is not worth its complexity it is " +
          "to remove it with its tests and docs, or, where only a part is not worth it, that part, naming what stays",
      }),
      unchanged: opt(bool({ description: "true when this finding is that the file is missing from the change or unchanged: the factory checks it against the change's paths" })),
    }),
    { description: "Every problem found, an empty list when the change is fine" },
  ),
  earlier: opt(
    arr(earlierFinding, {
      description:
        "Whether each earlier finding your brief lists for settling is settled: every one of them exactly once, by its id; leave it out when your brief lists none. " +
        "One that is not settled stays open as it is and counts for the verdict: name it here alone, never again in findings",
    }),
  ),
  report: opt(str({ description: "A report in Markdown for the user, not for whoever fixes: only when the review asks for one. It changes no finding and no approval" })),
  ui_checks: opt(
    arr(
      obj({
        check: str({ minLength: 1, description: "What was exercised in the preview: a UI check the review lists, under its name, or one you chose" }),
        result: oneOf(["passed", "failed", "not_checked"], { description: "passed, failed, or not_checked when it could not be run" }),
        screenshot: opt(str({ description: "Absolute path of the screenshot of a failing check: required when result is failed, a verdict without it is refused" })),
        detail: opt(str({ description: "What was seen, or why it was not checked" })),
      }),
      { description: "Every UI check of the running preview, those the review lists and your own; they never reject on their own: each failing one also needs its critical finding" },
    ),
  ),
});

export type SubmitVerdict = Static<typeof SUBMIT_VERDICT_SCHEMA>;

/** A finding of an older form: its severity has an earlier name, or it holds everything in `text` and names no fix. */
function readOlderFinding(stored: unknown): unknown {
  if (typeof stored !== "object" || stored === null) return stored;
  const recordedSeverity = "severity" in stored ? stored.severity : undefined;
  const finding = typeof recordedSeverity === "string" ? { ...stored, severity: readSeverity(recordedSeverity) } : stored;
  const isWithoutClaim = "text" in finding && !("claim" in finding);
  if (!isWithoutClaim) return finding;
  const { text, ...rest } = finding;
  return { ...rest, claim: text, fix: "" };
}

function readOlderVerdict(stored: unknown): unknown {
  const findings = (stored as { findings?: unknown } | null)?.findings;
  if (!Array.isArray(findings)) return stored;
  return { ...(stored as object), findings: findings.map(readOlderFinding) };
}

export const SUBMIT_VERDICT: AgentContract<SubmitVerdict> = {
  name: "submit_verdict",
  description: "Hand over the verdict of your review. Call it once you have judged the whole change, as the last thing you do.",
  schema: SUBMIT_VERDICT_SCHEMA,
  readOlderForm: readOlderVerdict,
};
