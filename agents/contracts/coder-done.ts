/** What a coder or documenter ends its work with: what it did and what is left, for its orchestrator, code and the next reviewer. */
import { arr, obj, opt, str, type Static } from "harness-bridge/schema";
import { CHANGELOG_FORMAT, COMMIT_TITLE_RULE, HISTORY_VOICE } from "./commit-message.ts";
import type { AgentContract } from "./contract.ts";
import { findingAnswer } from "./shapes.ts";

const CODER_DONE_SCHEMA = obj({
  done: str({ description: "What you changed and achieved, with the relevant numbers; your orchestrator reads it" }),
  changes: opt(
    arr(str(), {
      description:
        "The bullets of your commit message, one each without the leading `- `: what changed, and why where that is not obvious to a reader of the history. " +
        `They describe the task's whole change, also after a fix round, and replace your earlier list; [] when the task changed nothing. ${HISTORY_VOICE}`,
    }),
  ),
  title: opt(
    str({
      description: `The title of your commit, when the task's title is no commit title or the task has merged before. ${COMMIT_TITLE_RULE}`,
    }),
  ),
  changelog: opt(
    str({
      description: `The changelog entry, only for a task outside a wave in a repository that keeps a changelog. ${HISTORY_VOICE}. As markdown:\n${CHANGELOG_FORMAT}`,
    }),
  ),
  found: opt(arr(str(), {
      description:
        "What the request did not say, one each: what you found, and the decisions you took yourself, each with the alternative you rejected; " +
        "your orchestrator reads them",
    })),
  answers: opt(
    arr(
      obj({
        question: str({ description: "The fact the request asked you to report" }),
        answer: str({ description: 'The fact, also "not found" or "not measured"' }),
      }),
      { description: "The facts your request asked for, one each; your orchestrator reads them" },
    ),
  ),
  deviations: opt(
    arr(
      obj({
        text: str({ description: "Where you left the request or a contract" }),
        reason: str({ description: "Why" }),
      }),
      { description: "Your deviations from the request or a contract; your orchestrator reads them" },
    ),
  ),
  not_verified: opt(arr(str(), { description: "What you did not check, one each; your orchestrator reads them" })),
  open_points: arr(str(), {
    description:
      "Whatever someone still has to know, decide or do, also a deviation or unverified part that matters; [] when nothing is open. " +
      "An entry wakes your orchestrator, which reads it",
  }),
  findings: opt(
    arr(findingAnswer, {
      description:
        "What became of the points your request lists and of the review findings you were sent, read by code and the next reviewer. " +
        "Name only ids you were given or your request names (`finding-7` or a review finding's id), each once; one you leave out counts as open. " +
        "An answer holds until a later call answers that id again",
    }),
  ),
  unfinished: opt(
    obj(
      {
        files: arr(
          obj({
            path: str({ description: "The file, relative to the repository's root" }),
            state: str({ description: "How far it is" }),
          }),
          { description: "The state of each file you worked on" },
        ),
        next_steps: arr(str(), { description: "What remains to be done, in order" }),
      },
      { description: "Give it when your work was stopped before it was done, required after a stop at the output limit; code and your orchestrator read it" },
    ),
  ),
});

export type CoderDone = Static<typeof CODER_DONE_SCHEMA>;

export const CODER_DONE: AgentContract<CoderDone> = {
  name: "coder_done",
  description: "Hand over the report of your work. Call it once your work is finished, or when you are stopped at your output limit, as the last thing you do.",
  schema: CODER_DONE_SCHEMA,
};
