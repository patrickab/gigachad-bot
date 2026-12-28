/** The shapes that several contracts use. */
import { obj, oneOf, str } from "harness-bridge/schema";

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
