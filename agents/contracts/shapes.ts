/** The shapes several contracts and the factory's answers use, each defined here once. */
import { arr, int, lit, nullable, obj, oneOf, opt, str, union, type Static } from "harness-bridge/schema";

/** A text that must not be blank. */
export const filledText = (description: string) => str({ pattern: "\\S", description });

/** How much a finding matters; no severity of a review. */
export const IMPACTS = ["critical", "high", "medium"] as const;

export const EXPLORATION_CATEGORIES = ["bug", "security", "performance", "structure", "map error"] as const;

export const findingAnswer = obj({
  finding: str({ description: "The id of the finding or point, exactly as you were given it" }),
  answer: oneOf(["fixed", "rejected", "left_open"], {
    description: "fixed: done, the next review checks it. rejected: you hold that it is wrong or needs no change. left_open: valid but not done, it stays shown as open",
  }),
  reason: str({ minLength: 1, description: "What holds now, or why not; the next reviewer reads it" }),
});

export type FindingAnswer = Static<typeof findingAnswer>;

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

export const AUDIENCE_ENTRY = obj({
  text: str({ description: "The entry itself" }),
  audience: oneOf(["owner", "internal"], {
    description: "owner: the owner sees, uses or must decide it (it goes into the plan's owner notes); internal: how the factory or the code is built",
  }),
});

const fileEvidence = obj({
  file: filledText("One path relative to the repository's root"),
  line: int({ minimum: 1, description: "The line of that file itself, from 1 (look it up with `grep -n`)" }),
});

const commandEvidence = obj({
  command: filledText("A command you ran"),
  input: opt(str({ description: "What the command was given, cut to what matters; give input, output or both" })),
  output: opt(str({ description: "What the command printed, cut to what matters; give input, output or both" })),
});

/** A problem of the code that an agent reports for an exploration. */
export const codeFinding = obj({
  title: filledText("The problem or opportunity in one plain sentence, on one line"),
  category: oneOf(EXPLORATION_CATEGORIES, {
    description:
      "bug: the code does something other than what its callers or users rely on. security: someone reaches data or actions they should not. " +
      "performance: time or memory spent without need. structure: knowledge kept in several places, a missing or too costly abstraction, mixed concerns. " +
      "map error: a page of the repository's map that you may not correct says something the source contradicts",
  }),
  impact: oneOf(IMPACTS, {
    description:
      "critical: data loss, a security hole or a bottleneck that slows the whole system. high: a clear gain in a frequently used path, one abstraction " +
      "that replaces several copies, or a separation that lets a frequently changed part be understood on its own. medium: a real but local gain at " +
      "little added complexity. Low impact is not recorded; between two take the lower one",
  }),
  area: filledText("The deepest directory of the repository that holds all code concerned, as its path (`.` for the root), on one line"),
  problem: filledText("What happens, when and for whom, with the lines quoted that prove it; may be Markdown. Say what is wrong, not what to change"),
  evidence: arr(union([fileEvidence, commandEvidence]), {
    minItems: 1,
    description: "The places that show it, the clearest first; each either a file and line, or a command with its input or output",
  }),
  boundary: opt(
    arr(filledText("A folder relative to the repository's root"), {
      description:
        "Only for a finding of category structure about a line to draw between parts, else left out: the folders on its sides, at least two different ones",
    }),
  ),
});
