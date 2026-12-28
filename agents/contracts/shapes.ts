/** The shapes several contracts and the factory's answers use, each defined here once. */
import { bool, int, lit, nullable, obj, oneOf, opt, str, type Static } from "harness-bridge/schema";

const answerKind = oneOf(["fixed", "rejected", "left_open"], {
  description: "fixed: done, the next review checks it. rejected: you hold that it is wrong or needs no change. left_open: valid but not done, it stays shown as open",
});

export const findingAnswer = obj({
  finding: str({ description: "The id of the finding or point, exactly as you were given it" }),
  answer: answerKind,
  reason: str({ minLength: 1, description: "What holds now, or why not; the next reviewer reads it" }),
});

export type FindingAnswer = Static<typeof findingAnswer>;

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

export const earlierFinding = obj({
  finding: str({ description: "The id of the earlier finding, exactly as your brief lists it" }),
  is_settled: bool({ description: "true: it is closed, whatever its answer was. false: it stays open, do not report it again as a new finding" }),
  reason: str({ minLength: 1, description: "Why it is settled or still open; whoever fixes and the next reviewer read it" }),
});
export type EarlierFinding = Static<typeof earlierFinding>;

const rulingFields = {
  must_fix: bool({ description: "true: the finding stays open and has to be fixed. false: it is closed, do not report it anew" }),
  reason: str({ minLength: 1, description: "Why you decide so; whoever fixes and the next reviewer read it" }),
};

export const ruling = obj(rulingFields);

export const findingRuling = obj({
  finding: str({ description: "The id of the disputed finding, exactly as you were given it" }),
  ...rulingFields,
});
export type FindingRuling = Static<typeof findingRuling>;

export const findingToSettle = obj({
  finding,
  answer: nullable(answerKind, { description: "What whoever fixes answered, for you to check; null: it was not answered" }),
  reason: nullable(str(), { description: "The reason of that answer, for you to weigh; null without one" }),
  ruling: nullable(ruling, { description: "The decision on the dispute, which you follow; null when there is none" }),
}, { description: "One earlier finding as a review is given it." });
export type FindingToSettle = Static<typeof findingToSettle>;

export const KEYED_DECISION = obj({
  key: str({ description: "Your short name for the decision, kept for it: a-z 0-9 -, at most 40, e.g. sync-wakes-on-conflict" }),
  decision: str({ description: "What you decided" }),
  reason: str({ description: "Why, as far as a later reader needs it not to undo the decision" }),
});

export const AUDIENCE_ENTRY = obj({
  text: str({ description: "The entry itself" }),
  audience: oneOf(["owner", "internal"], {
    description: "owner: the owner sees, uses or must decide it (it goes into the plan's owner notes); internal: how the factory or the code is built",
  }),
});
