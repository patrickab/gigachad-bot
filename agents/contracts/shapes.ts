/** Shapes that several contracts use. */
import { obj, oneOf, str, type Static } from "harness-bridge/schema";

export const findingAnswer = obj({
  finding: str({ description: "The id of the finding or point, exactly as you were given it" }),
  answer: oneOf(["fixed", "rejected", "left_open"], {
    description: "fixed: done, the next review checks it. rejected: you hold that it is wrong or needs no change. left_open: valid but not done, it stays shown as open",
  }),
  reason: str({ minLength: 1, description: "What holds now, or why not; the next reviewer reads it" }),
});

export type FindingAnswer = Static<typeof findingAnswer>;
