/** What a scout that judges findings answers with: what became of each finding it checked, with its rating and explanation. */
import { arr, int, nullable, obj, oneOf, opt, type Schema, type Static } from "harness-bridge/schema";
import type { AgentContract } from "./contract.ts";
import { filledText, IMPACTS } from "./shapes.ts";

/** How large a gain, an added complexity or an effort is. */
export const LEVELS = ["high", "medium", "small"] as const;

export const CLOSING_OUTCOMES = ["not-real", "not-worth", "fixed", "outdated"] as const;
export const OUTCOMES = ["real", ...CLOSING_OUTCOMES, "duplicate"] as const;

export const MAX_SOLUTIONS = 3;

/** An optional field of an outcome: null means the same as leaving it out. */
const absentOrNull = <T>(schema: Schema<T>, description: string) => opt(nullable(schema, { description }));

const solution = obj({
  title: filledText("A few words"),
  description: filledText("What changes and what that means for the user, in plain words, no code"),
  effort: oneOf(LEVELS, { description: "The effort of this solution" }),
});

const explanation = obj({
  problem: filledText("What goes wrong, and when"),
  impact: filledText("Who notices it, and how often"),
  solutions: arr(solution, { minItems: 1, maxItems: MAX_SOLUTIONS, description: "Real alternatives" }),
  recommended: int({ minimum: 0, description: "The index of the solution you would take, counted from 0 and below the number of solutions" }),
  recommendation: filledText("Why that one and not the others"),
});

const outcome = obj({
  id: filledText("The id of the finding, as your brief names it"),
  outcome: oneOf(OUTCOMES, {
    description:
      "real: you saw the problem in the code, and solving it is worth the complexity that adds. not-real: it never existed, or no path leads to it. " +
      "fixed: a change has removed it. outdated: the code it is about is gone or was replaced. not-worth: it exists but solving it gains too little. " +
      "duplicate: another open finding names the same problem, so that one change settles both. A reopened finding can only be real",
  }),
  reason: filledText("What you checked and what decided it, with file and line, so that a reader needs no second look"),
  duplicate_of: absentOrNull(
    filledText("The id of a finding"),
    "Required with outcome duplicate: the id of the original, an open finding that is no duplicate and that you neither close nor merge",
  ),
  gain: absentOrNull(oneOf(LEVELS), "Required when you rate a real finding: what the solution you recommend gains"),
  complexity: absentOrNull(
    oneOf(LEVELS),
    "Required when you rate a real finding: the complexity the recommended solution adds. A small gain at high complexity is not-worth, except for a reopened finding",
  ),
  impact: absentOrNull(oneOf(IMPACTS), "Only to correct an impact of the finding that is plainly wrong"),
  explanation: absentOrNull(
    explanation,
    "For a real finding of critical or high impact, when your brief asks for it: for a person who does not know the code, in short plain sentences, " +
      "no internal name without saying what it is",
  ),
});

const FINDING_OUTCOMES_SCHEMA = obj({
  findings: arr(outcome, {
    description: "Exactly one outcome for each finding you were given, and one for any other open finding you close or merge",
  }),
});

export type FindingOutcomes = Static<typeof FINDING_OUTCOMES_SCHEMA>;

export const FINDING_OUTCOMES: AgentContract<FindingOutcomes> = {
  name: "finding_outcomes",
  description: "What became of the findings you checked in the code.",
  schema: FINDING_OUTCOMES_SCHEMA,
};
