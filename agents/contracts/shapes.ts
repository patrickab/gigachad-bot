/** The shapes several contracts use, each defined here once. */
import { obj, oneOf, str, type Static } from "harness-bridge/schema";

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
