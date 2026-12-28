/** The shapes several contracts and the factory's answers use, each defined here once. */
import { arr, int, lit, nullable, obj, oneOf, opt, str, type Static } from "harness-bridge/schema";

/** A decision with the reason a later reader needs; the receiver refuses a blank one. */
export const decision = obj({
  decision: str({ description: "What you decided, not blank" }),
  reason: str({ description: "Why, not blank" }),
});

/** Most severe first. */
const SEVERITIES = ["blocker", "major", "minor"] as const;

export const severity = oneOf(SEVERITIES, {
  description: "blocker: breaks the task or the build. major: a real bug or a missed requirement. Only these reject. minor: everything else; stored, it never rejects",
});
export type Severity = Static<typeof severity>;

/** Whether a finding of this severity rejects a review and starts a fix round. */
export const isRejecting = (level: Severity): boolean => level !== "minor";

/** The severity of a stored or received name; throws on a name that never was one. */
export function readSeverity(name: string): Severity {
  const known = SEVERITIES.find((candidate) => candidate === name);
  if (known === undefined) throw new Error(`unknown severity ${JSON.stringify(name)}, expected one of ${SEVERITIES.join(", ")}`);
  return known;
}

export const finding = obj({
  id: str({ description: "Given by the factory: short, opaque, unique among the findings of one task, wave or workspace" }),
  file: str({ description: "Path relative to the repository root" }),
  line: nullable(int(), { description: "Line in the new version of the file, null when no single line applies" }),
  severity,
  claim: str({ description: "What is wrong, precise and technical" }),
  failing_scenario: nullable(str(), { description: "How it fails; null when none is due, or in an older record" }),
  fix: nullable(str(), { description: "The smallest fix; null in an older record" }),
  unchanged: opt(lit(true, { description: "The finding is that the file is missing from the change or unchanged" })),
}, { description: "A review finding as the factory holds it." });
export type Finding = Static<typeof finding>;
