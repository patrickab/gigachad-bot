/** What the cheap model hands over when it puts a review's findings into plain language for the user. */
import { arr, obj, str, type Static } from "harness-bridge/schema";
import type { AgentContract } from "./contract.ts";

export const translatedFinding = obj({
  finding: str({ description: "The id of the finding this translates, copied exactly as the request gives it" }),
  problem: str({ description: "What is wrong, in plain language for the user" }),
  implications: arr(str(), { description: "What the problem means for the user, one consequence per entry" }),
});

export const findingTranslation = obj({
  summary: str({ description: "The whole review in one short sentence" }),
  translations: arr(translatedFinding, { description: "One entry for each finding of the review" }),
});

export type FindingTranslation = Static<typeof findingTranslation>;

export const FINDING_TRANSLATION: AgentContract<FindingTranslation> = {
  name: "finding_translation",
  description: "Hand over the findings of a code review in plain language for the user. Call it once, with every finding.",
  schema: findingTranslation,
};
