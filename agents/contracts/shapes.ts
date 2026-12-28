/** The shapes several contracts use, each defined here once. */
import { obj, str } from "harness-bridge/schema";

/** A decision with the reason a later reader needs; the receiver refuses a blank one. */
export const decision = obj({
  decision: str({ description: "What you decided, not blank" }),
  reason: str({ description: "Why, not blank" }),
});
