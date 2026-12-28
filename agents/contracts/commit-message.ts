/** The commit message of a change, as its coder or a committer hands it over, with the limits its receiver holds it to. */
import { obj, opt, str, type Static } from "harness-bridge/schema";
import type { AgentContract } from "./contract.ts";

export const COMMIT_TITLE_MAX_CHARS = 72;
/** The body goes to `git commit -m` as one argument. */
export const COMMIT_BODY_MAX_CHARS = 4096;
export const COMMIT_BODY_MAX_LINES = 50;

/** What a changelog entry holds, for every writer of one: the coder, the committer, the wave's orchestrator and a workspace's agent. */
export const CHANGELOG_FORMAT =
  "- at most 5 short `- ` bullets on what the user can do or notice now, in plain words; one bullet for a small change\n" +
  "- technical changes only when a maintainer needs them: a few bullets inside `<details><summary>What changed</summary>` and `</details>`, a blank line after the one and before the other\n" +
  "- a table or a ```mermaid diagram only when it replaces text\n" +
  "- no headings, no commit title";

const COMMIT_MESSAGE_SCHEMA = obj({
  title: str({
    description:
      "The commit's title: a conventional commit title (`type(scope): summary`, type one of feat, fix, refactor, perf, docs, test, chore, build, ci, style, revert), " +
      `one line of at most ${COMMIT_TITLE_MAX_CHARS} characters without control characters`,
  }),
  body: str({
    description:
      'The commit\'s body: one `- ` bullet line per notable change and nothing else, "" for none. ' +
      `At most ${COMMIT_BODY_MAX_LINES} lines and ${COMMIT_BODY_MAX_CHARS} characters, no control character but the newline`,
  }),
  changelog: opt(str({ description: `The change's changelog entry, which is not committed with the message; without one the body stands in. As markdown:\n${CHANGELOG_FORMAT}` })),
});

export type CommitMessage = Static<typeof COMMIT_MESSAGE_SCHEMA>;

export const COMMIT_MESSAGE: AgentContract<CommitMessage> = {
  name: "commit_message",
  description: "Hand over the commit message of the change. Call it when you are asked for the message.",
  schema: COMMIT_MESSAGE_SCHEMA,
};
