/** The reviews namespace: `reviews.findings` and `reviews.texts`, the factory's reviews for programs that keep them (`stats/reviews-export.ts`, contract review-records). Without a view they are offered to no agent. */
import { arr, opt, str } from "harness-bridge/schema";
import { action, namespace } from "./action.ts";
import { reviewFindingsExport, reviewTextsExport } from "../stats/reviews-export.ts";

const MAX_TEXT_IDS = 50;

export const REVIEWS = namespace({
  name: "reviews",
  actions: {
    "reviews.findings": action({
      summary: "Answer what reviews found and what became of it as rows, for programs that keep them",
      help: [
        "- Answers {version, release, at, findings}: one row per finding of the reviews figures.export answers for the same from; review and finding are its key",
        "- A finding carried over to later reviews is the row of the review that raised it",
        "- answers, settlements: what later reviews of its task or wave were told and said, oldest first; ruling: the wave's orchestrator's; point: a medium finding on its plan's list of points",
        "- Of a workspace's finding only its content: answers and settlements are empty, ruling and point null",
        "- Refused (invalid): from is no time",
      ].join("\n"),
      params: {
        from: opt(str({ description: "ISO time: only the findings of the waves and workspace reviews that ended at or after it. Default: all" })),
      },
      mutates: false,
      run: (params) => reviewFindingsExport(params),
    }),
    "reviews.texts": action({
      summary: "Answer the prompt, patch and report of reviews, for programs that keep them",
      help: [
        "- Answers {version, release, at, texts}: one row per known id, in any order; none for an unknown id and for a review with scope unchanged",
        "- null: not recorded, or not certain to be of this review's own run",
        "- tree: the reviewed state, kept by refs/factory/reviewed/<tree>; base: the commit it is based on; patch: what the reviewer was shown, of a since_ scope only what changed since the tree judged before",
        `- Refused (invalid): no id or more than ${MAX_TEXT_IDS}`,
      ].join("\n"),
      params: {
        ids: arr(str(), { description: `1 to ${MAX_TEXT_IDS} review ids, as reviews and workspaceReviews of figures.export give them`, minItems: 1, maxItems: MAX_TEXT_IDS }),
      },
      mutates: false,
      run: (params) => reviewTextsExport(params),
    }),
  },
});
