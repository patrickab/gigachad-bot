/** The shapes several contracts and the factory's answers use, each defined here once. */
import { arr, int, lit, nullable, obj, oneOf, opt, str, type Static } from "harness-bridge/schema";

/** A decision with the reason a later reader needs; the receiver refuses a blank one. */
export const decision = obj({
  decision: str({ description: "What you decided, not blank" }),
  reason: str({ description: "Why, not blank" }),
});

/** Most severe first. */
export const SEVERITIES = ["critical", "high", "medium"] as const;

export const severity = oneOf(SEVERITIES, {
  description: "critical: breaks the task or the build. high: a real bug or a missed requirement. Only these reject. medium: everything else; stored, it never rejects",
});
export type Severity = Static<typeof severity>;

/** Whether a finding of this severity rejects a review and starts a fix round. */
export const isRejecting = (level: Severity): boolean => level !== "medium";

/** The names older records and threads still hold. */
const OLDER_NAMES: ReadonlyMap<string, Severity> = new Map([["blocker", "critical"], ["major", "high"], ["minor", "medium"]]);

/** The severity of a stored or received name, an older one included; throws on a name that never was one. */
export function readSeverity(name: string): Severity {
  const known = SEVERITIES.find((candidate) => candidate === name) ?? OLDER_NAMES.get(name);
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

export const KEYED_DECISION = obj({
  key: str({ description: "Your short name for the decision, kept for it: a-z 0-9 -, at most 40, e.g. sync-wakes-on-conflict" }),
  decision: str({ description: "What you decided" }),
  reason: str({ description: "Why, as far as a later reader needs it not to undo the decision" }),
});

export const AUDIENCES = ["owner", "internal"] as const;

export const AUDIENCE_ENTRY = obj({
  text: str({ description: "The entry itself" }),
  audience: oneOf([...AUDIENCES], {
    description: "owner: the owner sees, uses or must decide it (it goes into the plan's owner notes); internal: how the factory or the code is built",
  }),
});
